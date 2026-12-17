package io.tlaloc.ir.inference

import io.tlaloc.core.io.JsonException
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The released sabicap/sabi-noema-1.5 checkpoint: its config reads as the
 * qwen3_5 family with the LoopRes adapter (layers 16..47 twice, 8
 * superblocks, the 23-tensor FP32 router), every backbone tensor maps, and
 * only the vision tower's are left over (this graph is text only).
 *
 * Reads headers only — no weight bytes — so it runs in milliseconds once the
 * checkpoint is in the HuggingFace cache. Skips without it; point
 * `TLALOC_SABI_NOEMA_CHECKPOINT` at a snapshot to override the cache.
 */
class HfSabiNoemaCheckpointTest {

    private fun checkpointDir(): Path? {
        System.getenv("TLALOC_SABI_NOEMA_CHECKPOINT")?.let { return Path.of(it).takeIf { p -> Files.isDirectory(p) } }
        val snapshots = Path.of(
            System.getProperty("user.home"),
            ".cache/huggingface/hub/models--sabicap--sabi-noema-1.5/snapshots",
        )
        if (!Files.isDirectory(snapshots)) return null
        return Files.list(snapshots).use { s ->
            s.filter { Files.isRegularFile(it.resolve("config.json")) }.findFirst().orElse(null)
        }
    }

    @Test
    fun theReleasedConfigReadsAsQwen35WithLoopRes() {
        val dir = checkpointDir()
        assumeTrue(dir != null, "sabi-noema-1.5 is not in the HF cache; set TLALOC_SABI_NOEMA_CHECKPOINT")
        HfCheckpoint.open(dir!!).use { ckpt ->
            val c = ckpt.config
            assertEquals(HfModelFamily.Qwen3_5, c.family)
            assertEquals("Qwen3_5ForConditionalGeneration", c.architecture)
            assertEquals(64, c.numLayers)
            assertEquals(5120, c.hiddenSize)
            assertEquals(248320, c.vocabSize)
            assertEquals(48, c.linearLayers.size)  // 48 Gated DeltaNet layers, 16 full attention
            assertEquals(
                LoopResConfig(loopStart = 16, loopEnd = 48, numLoops = 2, maxLoops = 3, numHeads = 8, queryRank = 128, window = 2),
                c.loopRes,
            )
            assertEquals(8, c.loopRes!!.numSuperblocks)
            assertEquals(9, c.loopRes!!.numSites)
            assertEquals(25, c.loopRes!!.keyIds)
            assertEquals(emptyList(), c.unsupportedFeatures())
            // Every tensor maps but the vision tower's: the graph is text only.
            val unmapped = ckpt.verifyInventory()
            assertTrue(unmapped.isNotEmpty(), "the checkpoint carries a vision tower")
            assertTrue(unmapped.all { it.startsWith("model.visual.") }, "unmapped: ${unmapped.take(8)}")
        }
    }

    @Test
    fun theAdapterTensorsHaveTheRoutersShapes() {
        val dir = checkpointDir()
        assumeTrue(dir != null, "sabi-noema-1.5 is not in the HF cache; set TLALOC_SABI_NOEMA_CHECKPOINT")
        HfCheckpoint.open(dir!!).use { ckpt ->
            assertEquals(23, HfDecoderNames.loopResRoles(ckpt.config.loopRes!!).size)
            fun dims(role: DecoderWeightRole) = ckpt.entry(role).dims
            assertEquals(listOf(5120), dims(DecoderWeightRole.LoopRes(LoopResPart.NORM_KEY)))
            assertEquals(listOf(5120), dims(DecoderWeightRole.LoopRes(LoopResPart.NORM_QUERY)))
            assertEquals(listOf(25, 5120), dims(DecoderWeightRole.LoopRes(LoopResPart.K_LOOP)))
            assertEquals(listOf(2, 9, 5120), dims(DecoderWeightRole.LoopRes(LoopResPart.W_PSEUDO)))
            assertEquals(listOf(9, 8, 25), dims(DecoderWeightRole.LoopRes(LoopResPart.REL_BIAS)))
            for (s in 0 until 9) {
                assertEquals(listOf(128, 5120), dims(DecoderWeightRole.LoopResQuery(s, up = false)))
                assertEquals(listOf(5120, 128), dims(DecoderWeightRole.LoopResQuery(s, up = true)))
            }
            // The adapter is stored BF16; staging widens it to the router's FP32.
            assertEquals("BF16", ckpt.entry(DecoderWeightRole.LoopRes(LoopResPart.K_LOOP)).wireDType)
            val slots = HfDecoderGraph.weightSlots(ckpt.config)
            val kLoop = slots.first { it.name == "loopKLoop" }
            assertEquals(io.tlaloc.core.F32, kLoop.type.dtype)
            assertEquals(listOf(25, 5120), kLoop.type.dims)
            val aq0 = slots.first { it.name == "loopAq0" }
            assertEquals(listOf(5120, 128), aq0.type.dims)  // math layout [in, out]
        }
    }

    @Test
    fun theDecodeShapeCarriesTheSecondPassPools() {
        val dir = checkpointDir()
        assumeTrue(dir != null, "sabi-noema-1.5 is not in the HF cache; set TLALOC_SABI_NOEMA_CHECKPOINT")
        HfCheckpoint.open(dir!!).use { ckpt ->
            val shape = ckpt.config.toDecodeModelShape(numBlocks = 64, blockSize = 16, stateSlots = 4)
            val spec = HfDecoderGraph.spec(ckpt.config, shape, DecodeBucket(1, 64))
            // 32 core layers x 2 pools for pass 2: 24 GDN state pairs, 8 KV pairs.
            assertEquals(64, spec.extraPools.size)
            assertEquals(48, spec.extraPools.count { it.third })
            assertEquals(16, spec.extraPools.count { !it.third })
            assertTrue(spec.extraPools.all { it.first.endsWith("P2") })
            assertTrue(spec.executableCacheKey("hash").contains("lr16-48x2h8q128"))
            // The graph builds and matches the contract.
            val fn = HfDecoderGraph.build(spec, ckpt.config)
            spec.verifySignature(fn, "HfSabiNoemaCheckpointTest")
        }
    }

    @Test
    fun anAdapterWithLayerLoraIsRefusedByName() {
        val json = """
            {"loop_start": 16, "loop_end": 48, "num_loops": 2, "max_loops": 3,
             "mixer_type": "loopres", "loopres_granularity": "superblock",
             "state_policy": "A_FULL", "kv_policy": "a_full",
             "lora_rank": 16, "loopres_num_heads": 8, "loopres_query_rank": 128}
        """.trimIndent()
        val target = HfDecoderConfig.parse(
            """
            {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
             "text_config": {"model_type": "qwen3_5_text", "hidden_size": 64, "intermediate_size": 128,
              "num_hidden_layers": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
              "vocab_size": 256, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
              "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}}
            """.trimIndent(),
        )
        val e = kotlin.runCatching { LoopResConfig.parse(json, target) }.exceptionOrNull()
        assertTrue(e is JsonException && e.message!!.contains("lora_rank"), "got: $e")
    }
}
