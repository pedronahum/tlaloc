import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlin.multiplatform)
}

kotlin {
    // §0.4.503 — A test harness, not a published library (it is excluded from publishing in the
    // root build). It depends on `:runtime-pjrt` and `:kptx`, so it must be at least
    // their target; 25 it is.
    jvmToolchain(25)

    jvm {
        compilations.configureEach {
            compileTaskProvider.configure {
                compilerOptions {
                    jvmTarget.set(JvmTarget.JVM_25)
                }
            }
        }
    }

    sourceSets {
        commonMain {
            dependencies {
                implementation(project(":core"))
                implementation(project(":ir"))
            }
        }
        commonTest {
            dependencies {
                implementation(kotlin("test"))
            }
        }
        jvmTest {
            dependencies {
                implementation(libs.kotest.assertions.core)
                implementation(project(":test-support"))
                implementation(libs.kotest.runner.junit5)
                // §0.4.274 — Phase 3 step 1 of the dual-track Llama-decoder
                // benchmark plan needs :stablehlo emit coverage on the
                // LlamaDecoderPrimal. Test-only dependency; the production
                // :benchmarks code stays on :core + :ir.
                implementation(project(":stablehlo"))
                // §0.4.286 — IREE compile probe of the LlamaDecoder MLIR:
                // first-contact assertion that the CPU baseline pipeline
                // produces valid IREE input (exit=0 from iree-compile via
                // IreeRuntime.compile). Test-only dependency.
                implementation(project(":runtime-iree"))
                // §0.4.308 — pure-Kotlin PJRT-XLA-CUDA benchmark via
                // PjrtSession (the FFM equivalent of the §0.4.299 Python
                // spike script). Test-only dependency.
                implementation(project(":runtime-pjrt"))
                // §0.4.344 — KptxTestKernels registers DSL-emitted PTX from
                // the :kptx production kernel library. Test-only dependency.
                implementation(project(":kptx"))
                // §0.4.444 — Phase F8: the :nn end-to-end training
                // certifications (compiled-GPU step via PjrtSession, PyTorch
                // convergence parity via the harness/python subprocess
                // pattern). Test-only dependency.
                implementation(project(":nn"))
                // §0.4.503 (Tier 3, item 3) — Symja became `compileOnly` in :ir, so it
                // no longer arrives here transitively. `HeadToHeadHarness` and
                // `BenchmarkPrimals` construct a `SymjaEngine` directly: without this
                // line the benchmark harness would coarsen engine-free and report
                // numbers for a different pipeline than the one it names.
                implementation(libs.symja.core)
            }
        }
    }
}

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
    // §0.4.308 — :benchmarks:jvmTest now exercises PjrtSession (FFM bindings
    // via java.lang.foreign). Same flag `:runtime-pjrt` uses; FFM became
    // stable in JDK 22 (JEP 454) so `--enable-preview` was dropped at §0.4.311.
    jvmArgs("--enable-native-access=ALL-UNNAMED")
}

// §0.4.236 — `./gradlew :benchmarks:dumpHarnessResults` runs
// `HeadToHeadHarnessMain.kt` against the jvmTest classpath, producing
// `build/harness-results-tlaloc.{csv,json}` for the user's cross-framework
// comparison workflow (Python references + `harness/python/aggregate.py`).
tasks.register<JavaExec>("dumpHarnessResults") {
    group = "verification"
    description = "Run HeadToHeadHarnessMain to dump Tlaloc-side harness results to build/"
    // The jvmTest compilation's classpath gives us everything: compiled main
    // sources of dependencies, compiled test sources of :benchmarks itself,
    // plus the test runtime libraries.
    dependsOn("jvmTestClasses")
    val jvmTest = kotlin.targets.getByName("jvm").compilations.getByName("test")
    classpath = files(jvmTest.runtimeDependencyFiles) +
        files(jvmTest.output.allOutputs) +
        files(jvmTest.compileDependencyFiles)
    mainClass.set("io.tlaloc.benchmarks.HeadToHeadHarnessMainKt")
    // Pass through harness configuration env vars from the Gradle invoker.
    environment(
        "TLALOC_HARNESS_OUTPUT_DIR",
        System.getenv("TLALOC_HARNESS_OUTPUT_DIR")
            ?: layout.buildDirectory.get().asFile.absolutePath,
    )
    System.getenv("TLALOC_HARNESS_WARMUP")?.let { environment("TLALOC_HARNESS_WARMUP", it) }
    System.getenv("TLALOC_HARNESS_MEASURED")?.let { environment("TLALOC_HARNESS_MEASURED", it) }
}

// Comprehensive 65-op Tlaloc (MetalHLO) vs MLX benchmark suite mirroring
// MetalHLO's MLXComparison benchmark categories and exact tensor shapes.
tasks.register<JavaExec>("mlxComparison") {
    group = "verification"
    description = "Run the 65-op Tlaloc (MetalHLO) vs MLX comparison benchmark suite"
    dependsOn("jvmTestClasses")
    val jvmTest = kotlin.targets.getByName("jvm").compilations.getByName("test")
    classpath = files(jvmTest.runtimeDependencyFiles) +
        files(jvmTest.output.allOutputs) +
        files(jvmTest.compileDependencyFiles)
    mainClass.set("io.tlaloc.benchmarks.TlalocMlxBenchSuiteKt")
    jvmArgs("--enable-native-access=ALL-UNNAMED", "-Xmx6g")
    for (envKey in listOf(
        "TLALOC_MLX_OPT",
        "TLALOC_MLX_QUICK",
        "TLALOC_MLX_CATEGORY",
        "TLALOC_MLX_FILTER",
        "TLALOC_MLX_BASELINE",
        "TLALOC_MLX_OUT",
        "METALHLO_PLUGIN_PATH",
        "METALHLO_OPT_LEVEL",
    )) {
        System.getenv(envKey)?.let { environment(envKey, it) }
    }
}
