package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The NemoChonk weight binding against the REAL checkpoint (skipped without it):
 * the inventory maps every trunk role (only vision/MTP left unmapped), the MXFP8
 * trunk and MXFP4 experts dequantize to finite values of the right shape, the GDP
 * conv kernels stage [K, C], and an MXFP4 expert converts to NVFP4 of the right sizes.
 */
class HfNemoChonkBindingTest {

    private fun checkpoint(): HfCheckpoint? {
        val override = System.getProperty("nemochonk.checkpoint")
        val candidates = listOfNotNull(
            override?.let { Path.of(it) },
            Path.of(System.getProperty("user.home"), ".cache", "tlaloc-checkpoints", "nemochonk"),
        )
        val dir = candidates.firstOrNull { Files.isRegularFile(it.resolve("params.json")) } ?: return null
        return HfCheckpoint.open(dir)
    }

    @Test
    fun theInventoryMapsEveryTrunkRole() {
        val ckpt = checkpoint()
        assumeTrue(ckpt != null, "no NemoChonk checkpoint")
        ckpt!!
        val unmapped = ckpt.verifyInventory(ckpt.config)
        // Only the vision encoder/projector and the MTP head (the text-only config reads
        // neither) remain — no language-model trunk tensor is left unmapped.
        val nonTrunk = listOf("vision_", "patch_merger", "pre_mm_projector", "mm_projector", "mtp")
        assertTrue(unmapped.all { p -> nonTrunk.any { p.startsWith(it) } }, "unexpected unmapped: ${unmapped.take(20)}")
        assertTrue(unmapped.none { it.startsWith("layers.") }, "a trunk layer tensor is unmapped")
        assertTrue(unmapped.isNotEmpty(), "the vision/MTP tensors are unmapped")
    }

    @Test
    fun theMxfp8TrunkAndMxfp4ExpertsStageFinite() {
        val ckpt = checkpoint()
        assumeTrue(ckpt != null, "no NemoChonk checkpoint")
        ckpt!!
        val config = ckpt.config.copy(weightDType = F32)
        val slots = HfDecoderGraph.weightSlots(config)
        fun staged(name: String): FloatArray {
            val i = slots.indexOfFirst { it.name == name }
            assertTrue(i >= 0, "no slot $name")
            return HfStagedWeights.stageAt(ckpt, config, i)
        }
        // A GDP conv kernel stages [K, C] from the file's [C, K].
        val qConv = staged("gdpQConv1d0")
        assertEquals(4 * 3072, qConv.size)
        assertTrue(qConv.all { it.isFinite() })
        // An MXFP8 trunk projection (attention.wq) dequantizes finite.
        val wq = staged("gdpQProj0")
        assertEquals(3072 * 3072, wq.size)
        assertTrue(wq.all { it.isFinite() })
        assertTrue(wq.any { it != 0f })
        // One MXFP4 expert dequantizes finite, [I, latent] (the full stack is streamed at export).
        val gu = ckpt.loadNamed("layers.7.experts.0.w1.weight").toF32Array()
        assertEquals(4096 * 768, gu.size)
        assertTrue(gu.all { it.isFinite() })
        assertTrue(gu.any { it != 0f })
        // An MXFP4 expert converts to NVFP4 of the right sizes.
        val q = ckpt.nvfp4Named("layers.7.experts.0.w1.weight")!!
        assertEquals(4096 * 768 / 2, q.codes.size)
        assertEquals(4096 * 768 / 16, q.scales.size)
        assertTrue(q.scale2 > 0f && q.scale2.isFinite())
    }
}
