package io.tlaloc.ir.inference

import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Qwen4-35B-A3B-FP8 read as the qwen4_exp family: the config's layers, streams,
 * n-gram memory, indexer and MTP layer; every tensor of the text model and the
 * MTP head mapped to a role with the dims the config gives, the n-gram table's
 * 128 FP8 shards stacking to the computed table under one per-tensor scale,
 * the routed experts stored per expert as block FP8, and the stored hash
 * constants equal to the computed ones. Reads headers and the hash buffers
 * only. Skips without the checkpoint.
 */
class HfQwen4MoeCheckpointTest {

    private fun snapshot(repo: String): Path? {
        val root = Path.of(System.getProperty("user.home"), ".cache/huggingface/hub", "models--" + repo.replace("/", "--"), "snapshots")
        if (!Files.isDirectory(root)) return null
        return Files.list(root).use { s -> s.toList().firstOrNull { Files.isRegularFile(it.resolve("config.json")) } }
    }

    @Test
    fun qwen4Fp8ReadsAsQwen4Exp() {
        val dir = snapshot("Qwen/Qwen4-35B-A3B-FP8")
        assumeTrue(dir != null, "needs Qwen/Qwen4-35B-A3B-FP8 in the HuggingFace cache")
        HfCheckpoint.open(dir!!).use { ckpt ->
            val c = ckpt.config
            assertEquals(HfModelFamily.Qwen4Exp, c.family)
            assertEquals(40, c.numLayers)
            assertEquals(GatedResidualConfig(streams = 4, lowRank = 256), c.gatedResidual)
            assertEquals(IndexerConfig(heads = 4, headDim = 128, budget = 2048, chunk = 4), c.indexer)
            assertEquals(MoeConfig(numExperts = 256, topK = 8, expertIntermediate = 512, sharedIntermediate = 512), c.moe)
            assertEquals(listOf(1), c.ple!!.layers)
            assertEquals(10, (0 until 40).count { c.layer(it).indexer })
            assertEquals(30, c.linearLayers.size)
            assertTrue(c.linearGateSigmoid && c.rotaryDim == 64)
            val table = DecoderWeightRole.Layer(1, DecoderLayerPart.PLE_TABLE)
            val shards = ckpt.tableShards(table)!!
            assertEquals(128, shards.size)
            val rows = shards.sumOf { ckpt.entryNamed(it).dims[0] }
            assertEquals(c.ple!!.tableRows(0), rows)
            assertEquals(c.ple!!.headDim, ckpt.entryNamed(shards[0]).dims[1])
            assertTrue(ckpt.tableScale(table) != null)
            assertEquals(ckpt.verifyPleBuffers(1).size, 3)
            // The routed experts are per-expert block FP8; the shared expert and gates stay bf16.
            val experts = DecoderWeightRole.Layer(3, DecoderLayerPart.EXPERTS_GATE_UP)
            val parts = ckpt.expertParts(experts)!!
            assertEquals(2 * 256, parts.size)
            assertTrue(ckpt.storesQuantized(experts))
            assertTrue(!ckpt.storesQuantized(DecoderWeightRole.Layer(3, DecoderLayerPart.SHARED_GATE_PROJ)))
            assertEquals(1, c.mtpLayers)
            assertTrue(c.mtpLayerSpec.gatedResidual && c.mtpLayerSpec.indexer)
            // With the MTP head's roles too.
            val unmapped = ckpt.verifyInventory(c.copy(mtpDraftTokens = 3))
            // The vision encoder, and the experts' block scales beside their codes.
            val other = unmapped.filterNot {
                it.startsWith("model.visual.") || it.endsWith(".weight_scale") || it.endsWith(".weight_scale_inv")
            }
            assertTrue(other.isEmpty(), "unmapped: ${other.take(10)}")
            println(
                "Qwen4-35B-A3B-FP8: ${unmapped.size} tensors unread (vision, scales); n-gram table $rows x ${c.ple!!.headDim} " +
                    "in ${shards.size} FP8 shards; hash constants as computed: ${c.ple!!.multipliers(0)}",
            )
        }
    }
}
