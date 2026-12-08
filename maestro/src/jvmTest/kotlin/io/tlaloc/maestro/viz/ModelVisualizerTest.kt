package io.tlaloc.maestro.viz

import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.parseJson
import io.tlaloc.ir.inference.DecodeGraphKind
import io.tlaloc.ir.inference.DecodeSlotRole
import io.tlaloc.maestro.TypeDescriptor
import io.tlaloc.maestro.serving.ServingBucketLadder
import io.tlaloc.maestro.serving.ServingEntry
import io.tlaloc.maestro.serving.ServingLinearState
import io.tlaloc.maestro.serving.ServingManifest
import io.tlaloc.maestro.serving.ServingModelShape
import io.tlaloc.maestro.serving.ServingSlot
import io.tlaloc.maestro.serving.ServingWeightFile
import io.tlaloc.maestro.serving.ServingWeightsPointer
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class ModelVisualizerTest {

    @Test
    fun `KernelClassifier distinguishes Tlaloc CUDA, cuBLAS, and XLA Triton GEMMs`() {
        val moe = KernelClassifier.classifyCudaKernel("ExpertGemmFp4Kernel")
        assertEquals(Subsystem.MOE, moe.subsystem)
        assertEquals(KernelOrigin.TLALOC_CUDA, moe.origin)
        assertEquals("triton/kernels/moe_fp4.cu", moe.sourceHint)

        val attn = KernelClassifier.classifyCudaKernel("PrefillKernelSparseF16_TQ8")
        assertEquals(Subsystem.ATTENTION, attn.subsystem)
        assertEquals(KernelOrigin.TLALOC_CUDA, attn.origin)
        assertEquals("triton/kernels/paged_attention.cu", attn.sourceHint)

        val gdnRec = KernelClassifier.classifyCudaKernel("GdnChunkRecurrence32Kernel")
        assertEquals(Subsystem.GDN, gdnRec.subsystem)
        assertEquals(KernelOrigin.TLALOC_CUDA, gdnRec.origin)

        val cublas = KernelClassifier.classifyCudaKernel("nvjet_sm121_qqsss_mma_128x176x128_2_32x88x128_tmaAB_bz_TNNN")
        assertEquals(Subsystem.DENSE_GEMM, cublas.subsystem)
        assertEquals(KernelOrigin.CUBLAS_GEMM, cublas.origin)

        // XLA Triton GEMM (used heavily in decode) must NOT be misclassified as cuBLAS
        val xlaDot = KernelClassifier.classifyCudaKernel("gemm_fusion_dot_540")
        assertEquals(Subsystem.DENSE_GEMM, xlaDot.subsystem)
        assertEquals(KernelOrigin.XLA_FUSION, xlaDot.origin)

        val route = KernelClassifier.classifyCudaKernel("RouteKernel")
        assertEquals(Subsystem.MOE, route.subsystem)
        assertEquals(KernelOrigin.TLALOC_CUDA, route.origin)
    }

    @Test
    fun `KernelClassifier maps Qwen4 weight names to exact layers and subsystems`() {
        val w0 = KernelClassifier.classifyWeight("inProj12")
        assertEquals(Subsystem.GDN, w0.subsystem)
        assertEquals(12, w0.layerIndex)

        val w1 = KernelClassifier.classifyWeight("expertsGateUp3Fp4Scale")
        assertEquals(Subsystem.MOE, w1.subsystem)
        assertEquals(3, w1.layerIndex)

        val w2 = KernelClassifier.classifyWeight("pleTable1")
        assertEquals(Subsystem.PLE, w2.subsystem)
        assertEquals(1, w2.layerIndex)

        val w3 = KernelClassifier.classifyWeight("qProjDraft4")
        assertEquals(Subsystem.DRAFT, w3.subsystem)
        assertTrue(w3.isDraft)

        val w4 = KernelClassifier.classifyWeight("embedTokens")
        assertEquals(Subsystem.HEAD_EMBED, w4.subsystem)
        assertTrue(w4.isEmbed)
    }

    @Test
    fun `ArtifactAnalyzer streams MLIR with huge dense constants and attributes static ops`() {
        val tmpDir = Files.createTempDirectory("tlaloc-viz-artifact-test")
        try {
            val bodiesDir = Files.createDirectories(tmpDir.resolve("bodies"))
            val bodyRel = "bodies/test_prefill.mlir"
            // Include a >25 KB dense constant line to verify streaming skips huge constant blobs safely.
            val hugeConst = "    %c0 = stablehlo.constant dense<[" + "0.1,".repeat(7000) + "0.1]> : tensor<7001xf32>"
            val mlir = """
                module {
                  func.func @main(%0: tensor<1x64xi32>, %10: tensor<64x128xf8E4M3FN>, %11: tensor<128x256xf8E4M3FN>, %12: tensor<128x128xf8E4M3FN>) -> tensor<1x64xf32> {
                $hugeConst
                    %a = stablehlo.custom_call @tlaloc_hc_prep(%10) : (tensor<64x128xf8E4M3FN>) -> tensor<64x128xf8E4M3FN>
                    %b = stablehlo.dot_general %a, %11, contracting_dims = [1] x [0] : (tensor<64x128xf8E4M3FN>, tensor<128x256xf8E4M3FN>) -> tensor<64x256xbf16>
                    %c = stablehlo.custom_call @tlaloc_gdn_prep(%b) : (tensor<64x256xbf16>) -> tensor<64x256xbf16>
                    %d = stablehlo.dot_general %a, %12, contracting_dims = [1] x [0] : (tensor<64x128xf8E4M3FN>, tensor<128x128xf8E4M3FN>) -> tensor<64x128xbf16>
                    %e = stablehlo.custom_call @tlaloc_paged_attention(%d) : (tensor<64x128xbf16>) -> tensor<64x128xbf16>
                    return %0 : tensor<1x64xi32>
                  }
                }
            """.trimIndent()
            Files.writeString(tmpDir.resolve(bodyRel), mlir)

            val manifest = ServingManifest(
                modelName = "Test/Hybrid-2L",
                modelHash = "test-hash-001",
                model = ServingModelShape(
                    vocabSize = 1024,
                    hiddenSize = 128,
                    numHeads = 4,
                    numKvHeads = 2,
                    headDim = 32,
                    numLayers = 2,
                    numBlocks = 16,
                    blockSize = 16,
                    dtype = "f32",
                    kvDtype = "f8e4m3fn",
                    linearState = ServingLinearState(
                        layers = listOf(0),
                        numSlots = 2,
                        convStateDims = listOf(2, 3, 256),
                        recurrentStateDims = listOf(2, 4, 32, 32),
                    ),
                    cudaKernels = true,
                ),
                bucketLadder = ServingBucketLadder(blockSize = 16, batch = listOf(1), context = listOf(64)),
                weights = ServingWeightsPointer(
                    format = "staged",
                    path = "weights",
                    embedded = false,
                    table = listOf(
                        ServingWeightFile("attnHcNorm0", "weights/w0", "bf16", listOf(128), 256L, "0".repeat(64)),
                        ServingWeightFile("inProj0", "weights/w1", "f8e4m3fn", listOf(128, 256), 32768L, "0".repeat(64)),
                        ServingWeightFile("qProj1", "weights/w2", "f8e4m3fn", listOf(128, 128), 16384L, "0".repeat(64)),
                    ),
                ),
                entries = listOf(
                    ServingEntry(
                        kind = DecodeGraphKind.PREFILL,
                        batch = 1,
                        context = 64,
                        tokensPerSeq = 64,
                        maxBlocksPerSeq = 4,
                        cacheKey = "test/prefill/b1/c64",
                        entryPoint = "main",
                        bodyPath = bodyRel,
                        bodyHash = "a".repeat(64),
                        programPath = "programs/prefill_b1_c64.json",
                        inputs = listOf(
                            ServingSlot("tokenIds", DecodeSlotRole.TOKEN_IDS, TypeDescriptor("i32", listOf(1, 64))),
                            ServingSlot("positions", DecodeSlotRole.POSITIONS, TypeDescriptor("i32", listOf(1, 64))),
                            ServingSlot("blockTables", DecodeSlotRole.BLOCK_TABLES, TypeDescriptor("i32", listOf(1, 4))),
                            ServingSlot("seqLens", DecodeSlotRole.SEQ_LENS, TypeDescriptor("i32", listOf(1))),
                            ServingSlot("slotMapping", DecodeSlotRole.SLOT_MAPPING, TypeDescriptor("i32", listOf(64))),
                            ServingSlot("stateSlots", DecodeSlotRole.STATE_SLOTS, TypeDescriptor("i32", listOf(1))),
                            ServingSlot("convState0", DecodeSlotRole.STATE_POOL_IN, TypeDescriptor("f32", listOf(2, 3, 256))),
                            ServingSlot("recurrentState0", DecodeSlotRole.STATE_POOL_IN, TypeDescriptor("f32", listOf(2, 4, 32, 32))),
                            ServingSlot("kPool1", DecodeSlotRole.KV_POOL_IN, TypeDescriptor("f8e4m3fn", listOf(16, 16, 2, 32))),
                            ServingSlot("vPool1", DecodeSlotRole.KV_POOL_IN, TypeDescriptor("f8e4m3fn", listOf(16, 16, 2, 32))),
                            ServingSlot("attnHcNorm0", DecodeSlotRole.WEIGHT, TypeDescriptor("f8e4m3fn", listOf(64, 128))),
                            ServingSlot("inProj0", DecodeSlotRole.WEIGHT, TypeDescriptor("f8e4m3fn", listOf(128, 256))),
                            ServingSlot("qProj1", DecodeSlotRole.WEIGHT, TypeDescriptor("f8e4m3fn", listOf(128, 128))),
                        ),
                        outputs = listOf(
                            ServingSlot("logits", DecodeSlotRole.LOGITS, TypeDescriptor("f32", listOf(1, 1024))),
                            ServingSlot("convState0Out", DecodeSlotRole.STATE_POOL_OUT, TypeDescriptor("f32", listOf(2, 3, 256))),
                            ServingSlot("recurrentState0Out", DecodeSlotRole.STATE_POOL_OUT, TypeDescriptor("f32", listOf(2, 4, 32, 32))),
                            ServingSlot("kPool1Out", DecodeSlotRole.KV_POOL_OUT, TypeDescriptor("f8e4m3fn", listOf(16, 16, 2, 32))),
                            ServingSlot("vPool1Out", DecodeSlotRole.KV_POOL_OUT, TypeDescriptor("f8e4m3fn", listOf(16, 16, 2, 32))),
                        ),
                        donationPairs = listOf(listOf(6, 1), listOf(7, 2), listOf(8, 3), listOf(9, 4)),
                    ),
                ),
            )
            Files.writeString(tmpDir.resolve(ServingManifest.FILE_NAME), manifest.toJson())

            val analyzed = ArtifactAnalyzer.analyze(tmpDir)
            assertEquals("Test/Hybrid-2L", analyzed.architecture.modelName)
            assertEquals(2, analyzed.architecture.numLayers)
            assertEquals(listOf(0), analyzed.architecture.linearLayers)
            assertTrue(analyzed.architecture.layers[0].hasLinearState)
            assertFalse(analyzed.architecture.layers[1].hasLinearState)

            val entry = analyzed.entries.single()
            assertEquals(2, entry.dotGeneralCount)
            assertEquals(1, entry.customCallCounts["@tlaloc_hc_prep"])
            assertEquals(1, entry.customCallCounts["@tlaloc_gdn_prep"])
            assertEquals(1, entry.customCallCounts["@tlaloc_paged_attention"])
            // 2 * 64 * 256 * 128 + 2 * 64 * 128 * 128 = 4,194,304 + 2,097,152 = 6,291,456 FLOPs
            assertEquals(6_291_456L, entry.estimatedTotalFlops)
            assertTrue(entry.opsByLayer[0]?.any { it.weights.contains("inProj0") } == true)
            assertTrue(entry.opsByLayer[1]?.any { it.weights.contains("qProj1") } == true)
        } finally {
            tmpDir.toFile().deleteRecursively()
        }
    }

    @Test
    fun `NsysProfileReader parses SQLite, splits executions, attributes layers, and renders offline HTML`() {
        val tmpDir = Files.createTempDirectory("tlaloc-viz-sqlite-test")
        try {
            val dbPrefill = tmpDir.resolve("prefill_p4096_n1.sqlite")
            val dbDecode = tmpDir.resolve("decode_p64_n2.sqlite")
            createSyntheticPrefillSqlite(dbPrefill)
            createSyntheticDecodeSqlite(dbDecode)

            val bundle = ModelVisualizer.buildBundle(
                artifactPath = null,
                profiles = listOf(
                    NsysProfileReader.ProfileInput(
                        label = "Test Prefill 4K",
                        sqlitePath = dbPrefill,
                        tokensProcessed = 4096,
                    ),
                    NsysProfileReader.ProfileInput(
                        label = "Test Decode x1",
                        sqlitePath = dbDecode,
                    ),
                ),
                title = "Synthetic <Test> Model",
            )

            assertEquals(2, bundle.profiles.size)
            val pre = bundle.profiles[0]
            assertEquals("NVIDIA GB10", pre.hardwareName)
            assertEquals("prefill", pre.workloadType)
            assertEquals(2, pre.totalExecutions)
            assertEquals(1, pre.distinctGraphIds)
            assertTrue(pre.gpuKernelTimeMs > 5.0)
            assertTrue(pre.throughputTokPerSec != null && pre.throughputTokPerSec > 0.0)
            // Verify 2 layers were segmented cleanly via 4 HcPrep anchors
            assertTrue(pre.layers.any { it.layerIndex == 0 })
            assertTrue(pre.layers.any { it.layerIndex == 1 })
            assertTrue(pre.bySubsystem.any { it.subsystem == Subsystem.MOE })
            assertTrue(pre.bySubsystem.any { it.subsystem == Subsystem.GDN })
            assertTrue(pre.bySubsystem.any { it.subsystem == Subsystem.ATTENTION })

            val dec = bundle.profiles[1]
            assertEquals("decode", dec.workloadType)
            assertTrue(dec.layers.any { it.layerIndex == 0 })
            assertTrue(dec.layers.any { it.layerIndex == 1 })
            // gemm_fusion_dot must be categorized as XLA_FUSION
            assertTrue(dec.kernels.any { it.shortName == "gemm_fusion_dot_540" && it.origin == KernelOrigin.XLA_FUSION })

            // Verify JSON payload parses cleanly with Tlaloc's strict JsonReader
            val jsonObj = parseJson(bundle.toJson()) as JsonObject
            assertNotNull(jsonObj["profiles"])

            // Verify HTML output is completely self-contained and safe
            val html = KernelVizHtmlRenderer.render(bundle)
            assertFalse("__TLALOC_VIZ_JSON_PAYLOAD__" in html)
            assertFalse("__TLALOC_VIZ_PAGE_TITLE__" in html)
            assertTrue("Synthetic &lt;Test&gt; Model" in html)
            assertFalse("https://" in html, "Visualizer HTML must not reference external CDN URLs")
            assertFalse("http://" in html, "Visualizer HTML must not reference external HTTP URLs")
            assertTrue("ExpertGemmFp4Kernel" in html)
            assertTrue("PrefillKernelSparseF16_TQ8" in html)
        } finally {
            tmpDir.toFile().deleteRecursively()
        }
    }

    private fun createSyntheticPrefillSqlite(dbPath: Path) {
        val sql = """
            CREATE TABLE TARGET_INFO_GPU (name TEXT);
            INSERT INTO TARGET_INFO_GPU VALUES ('NVIDIA GB10');
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO StringIds VALUES
              (1, 'loop_broadcast_fusion_1'),
              (2, 'HcPrepFastN4Kernel'),
              (3, 'nvjet_sm121_qqsss_mma_128x176x128'),
              (4, 'HcMixVec8Kernel'),
              (5, 'GdnChunkPrepKernel'),
              (6, 'GdnChunkRecurrence32Kernel'),
              (7, 'ExpertGemmFp4Kernel'),
              (8, 'PrefillKernelSparseF16_TQ8'),
              (9, 'Fp4GemmKernel');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, copyKind INTEGER, bytes INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
              start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER,
              gridX INTEGER, gridY INTEGER, gridZ INTEGER,
              blockX INTEGER, blockY INTEGER, blockZ INTEGER,
              registersPerThread INTEGER, staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
              graphId INTEGER, streamId INTEGER
            );
            -- Execution 0 (warmup) + Execution 1 (steady state, 2 layers: L0 GDN + MoE, L1 Attn + MoE)
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
              (100000, 110000, 1, 16384),
              (2000000, 2010000, 2, 4096),
              (3000000, 3010000, 1, 16384),
              (12000000, 12010000, 2, 4096);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
              -- Exec 0
              (200000, 1800000, 7, 7, 4, 272, 1, 256, 1, 1, 254, 0, 88064, 100, 7),
              -- Exec 1: Embed
              (3100000, 3200000, 1, 1, 128, 1, 1, 128, 1, 1, 24, 0, 0, 100, 7),
              -- Layer 0 (GDN + MoE)
              (3210000, 3610000, 2, 2, 4096, 1, 1, 256, 1, 1, 64, 0, 192, 100, 7),
              (3620000, 3920000, 3, 3, 16, 3, 1, 64, 4, 1, 255, 0, 78848, 100, 7),
              (3930000, 4230000, 4, 4, 1, 4096, 1, 256, 1, 1, 57, 0, 80, 100, 7),
              (4240000, 4740000, 5, 5, 64, 32, 1, 256, 1, 1, 82, 0, 45056, 100, 7),
              (4750000, 5450000, 6, 6, 4, 32, 1, 256, 1, 1, 80, 0, 32000, 100, 7),
              (5460000, 5860000, 2, 2, 4096, 1, 1, 256, 1, 1, 64, 0, 192, 100, 7),
              (5870000, 6170000, 4, 4, 1, 4096, 1, 256, 1, 1, 57, 0, 80, 100, 7),
              (6180000, 7480000, 7, 7, 4, 272, 1, 256, 1, 1, 254, 0, 88064, 100, 7),
              -- Layer 1 (Sparse Attn + MoE)
              (7500000, 7900000, 2, 2, 4096, 1, 1, 256, 1, 1, 64, 0, 192, 100, 7),
              (7910000, 8210000, 4, 4, 1, 4096, 1, 256, 1, 1, 57, 0, 80, 100, 7),
              (8220000, 9620000, 8, 8, 512, 2, 1, 128, 1, 1, 254, 0, 36864, 100, 7),
              (9630000, 10030000, 2, 2, 4096, 1, 1, 256, 1, 1, 64, 0, 192, 100, 7),
              (10040000, 10340000, 4, 4, 1, 4096, 1, 256, 1, 1, 57, 0, 80, 100, 7),
              (10350000, 11650000, 7, 7, 4, 272, 1, 256, 1, 1, 254, 0, 88064, 100, 7),
              -- LM Head
              (11660000, 11900000, 9, 9, 128, 1, 1, 256, 1, 1, 64, 0, 4096, 100, 7);
        """.trimIndent()
        runSqlite(dbPath, sql)
    }

    private fun createSyntheticDecodeSqlite(dbPath: Path) {
        val sql = """
            CREATE TABLE TARGET_INFO_GPU (name TEXT);
            INSERT INTO TARGET_INFO_GPU VALUES ('NVIDIA GB10');
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO StringIds VALUES
              (1, 'gemm_fusion_dot_540'),
              (2, 'GatedDeltaKernel'),
              (3, 'RouteKernel'),
              (4, 'ExpertGemmKernel'),
              (5, 'PrefillKernelTc'),
              (6, 'Fp4GemmKernel');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, copyKind INTEGER, bytes INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
              start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER,
              gridX INTEGER, gridY INTEGER, gridZ INTEGER,
              blockX INTEGER, blockY INTEGER, blockZ INTEGER,
              registersPerThread INTEGER, staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
              graphId INTEGER, streamId INTEGER
            );
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
              (10000, 12000, 1, 64),
              (3000000, 3002000, 2, 64);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
              (20000, 220000, 1, 1, 32, 1, 1, 128, 1, 1, 64, 0, 8192, 5, 7),
              (230000, 430000, 2, 2, 32, 1, 1, 128, 1, 1, 64, 0, 4096, 5, 7),
              (440000, 480000, 3, 3, 1, 1, 1, 256, 1, 1, 32, 0, 1024, 5, 7),
              (490000, 1290000, 4, 4, 8, 16, 1, 256, 1, 1, 128, 0, 16384, 5, 7),
              (1300000, 1500000, 1, 1, 32, 1, 1, 128, 1, 1, 64, 0, 8192, 5, 7),
              (1510000, 1710000, 5, 5, 16, 1, 1, 128, 1, 1, 128, 0, 32768, 5, 7),
              (1720000, 1760000, 3, 3, 1, 1, 1, 256, 1, 1, 32, 0, 1024, 5, 7),
              (1770000, 2570000, 4, 4, 8, 16, 1, 256, 1, 1, 128, 0, 16384, 5, 7),
              (2580000, 2900000, 6, 6, 64, 1, 1, 256, 1, 1, 64, 0, 4096, 5, 7);
        """.trimIndent()
        runSqlite(dbPath, sql)
    }

    @Test
    fun `ChromeTraceProfileReader parses TPU XProf JSON via ProfileReaderRegistry`() {
        val tmpDir = Files.createTempDirectory("tlaloc-viz-tpu-test")
        try {
            val traceFile = tmpDir.resolve("qwen4_tpu_v6e.trace.json")
            Files.writeString(
                traceFile,
                """
                {
                  "traceEvents": [
                    {"ph":"M","pid":1,"name":"process_name","args":{"name":"/device:TPU:0 (TPU v6e)"}},
                    {"ph":"X","pid":1,"tid":0,"ts":1000.0,"dur":420.0,"name":"pallas_flash_attention_layer3","cat":"TPU","args":{"flops":12000000000,"bytes_accessed":64000000,"vmem_bytes":16777216,"mxu_utilization_pct":74,"layer":3}},
                    {"ph":"X","pid":1,"tid":0,"ts":1430.0,"dur":680.0,"name":"megablox_gmm_moe_layer3","cat":"TPU","args":{"flops":48000000000,"bytes_accessed":180000000,"vmem_bytes":12582912,"mxu_utilization_pct":81,"layer":3}},
                    {"ph":"X","pid":1,"tid":0,"ts":2120.0,"dur":140.0,"name":"all-reduce.12","cat":"ICI","args":{"bytes_accessed":16777216,"layer":3}}
                  ]
                }
                """.trimIndent(),
            )

            val reader = ProfileReaderRegistry.readerFor(traceFile)
            assertEquals("chrome-trace", reader.id)

            val bundle = ModelVisualizer.buildBundle(
                artifactPath = null,
                profiles = listOf(
                    NsysProfileReader.ProfileInput(
                        label = "TPU v6e Prefill",
                        sqlitePath = traceFile,
                        tokensProcessed = 4096,
                    ),
                ),
            )
            val p = bundle.profiles.single()
            assertEquals(AcceleratorKind.TPU, p.accelerator)
            assertEquals("/device:TPU:0 (TPU v6e)", p.hardwareName)
            assertEquals(3, p.launchCount)
            assertTrue(p.bySubsystem.any { it.subsystem == Subsystem.ATTENTION })
            assertTrue(p.bySubsystem.any { it.subsystem == Subsystem.MOE })
            assertTrue(p.impliedTflops != null && p.impliedTflops > 0.0)
            assertTrue(p.impliedBandwidthGbs != null && p.impliedBandwidthGbs > 0.0)
            assertTrue(p.timeline.any { it.extraMetrics["device_plane"] == "/device:TPU:0 (TPU v6e)" })

            val html = KernelVizHtmlRenderer.render(bundle)
            assertTrue("pallas_flash_attention_layer3" in html)
            assertTrue("\"accelerator\":\"tpu\"" in html)
        } finally {
            tmpDir.toFile().deleteRecursively()
        }
    }

    private fun runSqlite(dbPath: Path, sql: String) {
        val proc = ProcessBuilder("sqlite3", dbPath.toAbsolutePath().toString()).start()
        proc.outputStream.bufferedWriter().use { it.write(sql) }
        val err = proc.errorStream.bufferedReader().readText()
        val code = proc.waitFor()
        check(code == 0) { "sqlite3 setup failed ($code): $err" }
    }
}
