package io.tlaloc.maestro.serving

import io.tlaloc.ir.inference.DecodeBucketPolicy
import io.tlaloc.ir.inference.DecodeSlotRole
import io.tlaloc.ir.inference.HfCheckpoint
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * A Sabi-Noema-1.5 artifact (the tiny fixture of HfSabiNoemaParityTest):
 * tlaloc-serving-v4 with the LoopRes core published in the manifest, the
 * second pass's pools in every entry (state pools for the core's Gated
 * DeltaNet layers, KV pools for its attention ones), and the adapter in the
 * model hash.
 */
class LoopResArtifactExportTest {

    private val dir = Path.of("..", "ir", "src", "jvmTest", "resources", "io", "tlaloc", "ir", "inference", "tiny_sabi_noema")

    private fun export(out: Path): ServingManifest = HfCheckpoint.open(dir).use { ckpt ->
        HfServingExport.export(
            ckpt = ckpt,
            dir = out,
            policy = DecodeBucketPolicy(maxBatch = 2, maxContext = 32, blockSize = 4, minContext = 32),
            numBlocks = 17,
            stateSlots = 3,
            prefillChunk = 8,
        )
    }

    @Test
    fun theArtifactPublishesTheLoopResCoreAndItsSecondPassPools() {
        val out = Files.createTempDirectory("sabi-noema-artifact")
        val m = export(out)
        assertEquals(ServingManifest.SCHEMA_VERSION_4, m.schemaVersion)
        assertEquals(ServingLoopRes(loopStart = 4, loopEnd = 12, numLoops = 2, numHeads = 8, queryRank = 8), m.model.loopRes)
        assertTrue(":lr4-12x2h8q8" in m.modelHash, m.modelHash)
        val back = ServingManifest.fromJson(Files.readString(out.resolve(ServingManifest.FILE_NAME)))
        assertEquals(m, back)
        // 12 linear layers x 2 pools, plus the core's 6 linear layers x 2 for pass 2.
        // 4 attention layers x 2 KV pools, plus the core's 2 attention layers x 2 for pass 2.
        for (e in m.entries) {
            assertEquals(36, e.inputs.count { it.role == DecodeSlotRole.STATE_POOL_IN }, e.entryId)
            assertEquals(12, e.inputs.count { it.role == DecodeSlotRole.KV_POOL_IN }, e.entryId)
            assertEquals(12, e.inputs.count { it.role == DecodeSlotRole.STATE_POOL_IN && it.name.endsWith("P2") }, e.entryId)
            assertEquals(4, e.inputs.count { it.role == DecodeSlotRole.KV_POOL_IN && it.name.endsWith("P2") }, e.entryId)
            for ((i, o) in e.donationPairs) assertEquals(e.inputs[i].type, e.outputs[o].type, e.entryId)
        }
        // The router's tensors are staged weights of the artifact.
        assertTrue(m.weights.table.any { it.name == "loopKLoop" })
        assertTrue(m.weights.table.any { it.name == "loopAq0" })
    }

    @Test
    fun theTritonModelAdmitsNoMoreSequencesThanStateSlots() {
        val m = export(Files.createTempDirectory("sabi-noema-artifact"))
        val cfg = TritonModelRepository.config(m, "sabi_noema")
        assertTrue("max_candidate_sequences: 3\n" in cfg, cfg)
    }
}
