package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.core.HostF32Storage
import io.tlaloc.core.io.SafetensorsFileWriter
import io.tlaloc.core.io.SafetensorsTensor
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * [HfCheckpoint.open] ingests a Mistral `params.json` checkpoint (NemoChonk): no
 * `config.json`, the consolidated safetensors sharding, and the Megatron head name.
 * A tiny fixture (the real params.json + a minimal shard) exercises the ingestion path;
 * the config comes from params.json, the head presence from `output.weight`.
 */
class NemoChonkIngestionTest {
    @Test
    fun opensParamsJsonCheckpointWithConsolidatedSharding() {
        val dir = Files.createTempDirectory("nemochonk-ingest")
        try {
            val params = NemoChonkIngestionTest::class.java
                .getResource("/io/tlaloc/ir/inference/nemochonk_params.json")!!.readText()
            Files.writeString(dir.resolve("params.json"), params)

            val shard = "consolidated-00001-of-00001.safetensors"
            SafetensorsFileWriter.write(
                dir.resolve(shard),
                listOf(
                    SafetensorsTensor("output.weight", F32, intArrayOf(2, 2), HostF32Storage(FloatArray(4))),
                    SafetensorsTensor("tok_embeddings.weight", F32, intArrayOf(2, 2), HostF32Storage(FloatArray(4))),
                ),
            )
            Files.writeString(
                dir.resolve("consolidated.safetensors.index.json"),
                """{"weight_map":{"output.weight":"$shard","tok_embeddings.weight":"$shard"}}""",
            )

            HfCheckpoint.open(dir).use { ck ->
                assertEquals(HfModelFamily.NemoChonk, ck.config.family)
                assertEquals("NemoChonkForCausalLM", ck.config.architecture)
                assertEquals(3072, ck.config.hiddenSize)
                assertEquals(44, ck.config.numLayers)
                assertEquals(262144, ck.config.vocabSize)
                assertEquals(3, ck.config.linearAttention!!.numHouseholder)
                assertEquals(768, ck.config.moe!!.expertLatentDim)
                assertEquals(2048, ck.config.dsa!!.topk)
                assertTrue(ck.config.gatedResidual!!.hasRetention)
            }
        } finally {
            dir.toFile().deleteRecursively()
        }
    }
}