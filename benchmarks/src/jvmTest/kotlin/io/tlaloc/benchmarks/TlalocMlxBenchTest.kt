package io.tlaloc.benchmarks

import io.tlaloc.runtime.pjrt.PjrtBinaries
import io.tlaloc.runtime.pjrt.PjrtSession
import io.tlaloc.runtime.pjrt.PjrtTarget
import io.tlaloc.runtime.pjrt.ffm.CompileOptions
import io.tlaloc.stablehlo.toStablehlo
import org.junit.jupiter.api.Assumptions.assumeTrue
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Certifies [TlalocMlxBenchSuite]:
 *  1. All 65 benchmark specs have unique IDs, cover all 8 MetalHLO/MLX categories,
 *     and lower cleanly from Tlaloc DXIR to valid StableHLO MLIR.
 *  2. On Apple Silicon with MetalHLO present, one representative op from each of
 *     the 8 categories compiles and executes through [PjrtSession] (`O3`).
 */
class TlalocMlxBenchTest {

    @Test
    fun all65SpecsLowerToValidStableHlo() {
        val all = TlalocMlxBenchSuite.all
        assertEquals(65, all.size, "expected 65 benchmarks matching MetalHLO's MLX suite")
        assertEquals(65, all.map { it.id }.toSet().size, "duplicate benchmark IDs")
        assertEquals(
            setOf(
                "matrix",
                "arithmetic",
                "reduction",
                "convolution",
                "normalization",
                "model_transformer",
                "indexing",
                "model_mlp",
            ),
            all.map { it.category }.toSet(),
        )
        for (spec in all) {
            val fn = spec.buildFunction()
            val mlir = fn.toStablehlo()
            assertTrue("func.func @" in mlir, "${spec.id}: invalid StableHLO emission")
        }
    }

    @Test
    fun smokeRunOnePerCategoryOnMetalHloO3() {
        assumeTrue(PjrtBinaries.metalPluginPath != null && PjrtBinaries.metalAvailable, "MetalHLO not available")
        val representatives = listOf(
            "MAT-DOT-001",
            "ARITH-B-001",
            "RED-001",
            "CONV-008",
            "NORM-LN-001",
            "ATTN-001",
            "IDX-001",
            "MLP-INF-001",
        )
        val byId = TlalocMlxBenchSuite.all.associateBy { it.id }
        PjrtSession(
            target = PjrtTarget.Metal,
            compileOptions = CompileOptions(optimizationLevel = CompileOptions.EffortLevel.O3),
        ).use { session ->
            for (id in representatives) {
                val timing = TlalocMlxBenchSuite.measure(session, byId.getValue(id), warmup = 2, iterations = 5)
                assertTrue(timing.meanMs > 0.0 && timing.meanMs.isFinite(), "$id: invalid timing $timing")
            }
        }
    }
}
