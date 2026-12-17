import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlin.multiplatform)
}

kotlin {
    // §0.4.503 — BUILD on JDK 25, EMIT Java 21 bytecode. The two numbers differ on
    // purpose. §0.4.311 moved the whole repository to JDK 25 for ONE reason: the
    // Foreign Function & Memory API went stable in JEP 454, and Tlaloc's PJRT and
    // CUDA bindings are FFM. That reason applies to `:runtime-pjrt`, `:runtime-cuda`
    // and `:kptx` — and to nothing in this module. Emitting 25 bytecode here made
    // JDK 25 a floor for every consumer of the LIBRARY, a cost with no matching
    // benefit. The authoritative per-module table, and the gate that reads the
    // emitted .class files back, live in the root build.gradle.kts
    // (`tlalocJvmTargets` / `verifyJvmTarget`).
    jvmToolchain(25)

    jvm {
        compilations.configureEach {
            compileTaskProvider.configure {
                compilerOptions {
                    jvmTarget.set(JvmTarget.JVM_21)
                }
            }
        }
        // `-Xjdk-release=21` on the MAIN compilation is what makes "this jar runs on
        // a JDK 21" a checked claim rather than a bytecode-version coincidence.
        // Without it the compiler still resolves against JDK 25's class library, so a
        // call to a JDK 22+ method would compile happily into 21 bytecode and then
        // fail at run time with NoSuchMethodError — the exact silent degradation the
        // house rules forbid. MAIN only: the test compilations run on the toolchain
        // JDK and are free to use everything it has.
        compilations.named("main").configure {
            compileTaskProvider.configure {
                compilerOptions {
                    freeCompilerArgs.add("-Xjdk-release=21")
                }
            }
        }
        // The exporters' `main` entry points. A separate compilation so the
        // published jar carries the export API and no command-line programs;
        // it sees the main compilation and its runtime classpath, not jvmTest's.
        // Nothing publishes it.
        compilations.create("tools") {
            associateWith(this@jvm.compilations.getByName("main"))
            compileTaskProvider.configure {
                compilerOptions {
                    freeCompilerArgs.add("-Xjdk-release=21")
                }
            }
        }
    }

    sourceSets {
        commonMain {
            dependencies {
                // api, not implementation: :core, :ir and :autograd types appear in
                // this module's public signatures (program { } takes a body over
                // autograd's Tracer), so a consumer of it alone can name them.
                api(project(":core"))
                api(project(":ir"))
                api(project(":autograd"))
                implementation(project(":stablehlo"))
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
                implementation(libs.kotest.runner.junit5)
            }
        }
        // The tools compilation ONLY. `servedSloBench` measures a Triton-served
        // model through :endpoint's TritonClient, and no published artifact may
        // depend on it: the tools compilation is what keeps command-line
        // programs (and their dependencies) out of the published jar.
        val jvmTools by getting {
            dependencies {
                implementation(project(":endpoint"))
            }
        }
    }
}

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
    // §0.4.480 (H3c-3). Gradle forks a Test JVM at a 512 MB default heap, and
    // HfLlamaServingArtifactTest EXPORTS a real TinyLlama-1.1B: each staged
    // weight is read as bf16, widened to f32, transposed (so it exists twice
    // for the duration) and serialised to a ByteArray before it is written.
    // The embedding table alone is 32000x2048 = 262 MiB of f32 plus its byte
    // buffer. 2 GB is the peak-per-tensor budget with headroom; the export is
    // deliberately ONE TENSOR AT A TIME (`stageWeight` is a callback, not a
    // `List<FloatArray>`) so 4.2 GiB of weights never has to be resident —
    // which is why this number is 2 GB and not :ir's 8 GB.
    maxHeapSize = "2g"
    // BoundedManifestConformanceTest reads the shared manifest fixtures.
    inputs.dir(rootProject.file("harness/bounded-manifest-conformance/valid"))
    inputs.dir(rootProject.file("harness/bounded-manifest-conformance/invalid"))
}

/**
 * §0.4.477 (H7) — `exportServingArtifact`: the sanctioned way to write a
 * serving artifact directory outside a test.
 *
 * INFERENCE_SERVING_AUDIT.md §5 carried this as WRITTEN-BUT-UNCERTIFIED
 * item 3: the reference exporter's `main` has existed since H3a and is the
 * documented entry point, but nothing assembled its classpath, so the only
 * *certified* way to obtain an artifact was to be inside
 * `ServingArtifactExportRunTest`. That is fine for a test and useless for a
 * runbook: the live-vLLM certification needs a directory a shell can point
 * `$TLALOC_SERVING_ARTIFACT` at.
 *
 *     ./gradlew :maestro:exportServingArtifact -PoutDir=/abs/path
 *
 * The classpath is the `tools` compilation's: jvmMain's output and runtime
 * classpath plus the `main` entry point, which is kept out of the published jar.
 * NOT jvmTest's. The distinction is the point: if the exporter needed a test
 * fixture to run, the artifact would be a test fixture, and H3a's whole
 * claim (the directory is the deployment) would be a claim about the test
 * source set.
 */
tasks.register<JavaExec>("exportServingArtifact") {
    group = "tlaloc"
    description = "Write the reference serving artifact (manifest + StableHLO bodies) to -PoutDir"
    val tools = kotlin.jvm().compilations.getByName("tools")
    dependsOn(tools.compileTaskProvider)
    classpath(tools.output.allOutputs, tools.runtimeDependencyFiles)
    mainClass.set("io.tlaloc.maestro.serving.ExportReferenceServingArtifactKt")
    // §0.4.503 — the launcher is a KNOB now, defaulting to the JDK this repository
    // builds with. `-PexportJdk=21` is the certification lane for `:maestro`'s new
    // 21 bytecode target: the export then runs on a JDK 21 against the jvmMain
    // runtime classpath (`:core`, `:ir`, `:autograd`, `:stablehlo` — all 21), so a
    // JDK 22+ dependency anywhere in that graph surfaces as an
    // UnsupportedClassVersionError instead of as a claim in a README. It is a knob
    // and not simply 21 because this task is a documented runbook command
    // (docs/TPU_RUNBOOK.md, INFERENCE_SERVING_AUDIT.md) and making it need a second
    // JDK that Gradle cannot auto-detect would be a regression for its actual users.
    // Requires `JDK21_HOME` (see gradle.properties' installations.fromEnv line).
    javaLauncher.set(
        javaToolchains.launcherFor {
            languageVersion.set(
                JavaLanguageVersion.of(
                    (project.findProperty("exportJdk") as String?)?.toIntOrNull() ?: 25,
                ),
            )
        },
    )
    argumentProviders.add(
        CommandLineArgumentProvider {
            listOf(
                (project.findProperty("outDir") as String?)
                    ?: layout.buildDirectory.dir("serving-artifact").get().asFile.absolutePath,
            )
        },
    )
}

/**
 * `exportTritonExamples`: regenerate the example model repository served by the
 * Triton `tlaloc` backend (triton/README.md).
 *
 *     ./gradlew :maestro:exportTritonExamples -PoutDir=$PWD/triton/examples
 *
 * Writes the models' StableHLO text emitted by Tlaloc under
 * `model_repository/<model>/1/` and `reference/<model>.json` (the DXIR
 * interpreter's result for the same graph). The `config.pbtxt` files of the
 * function models are written by hand and not touched, and so is the
 * hand-written `dtypes_small`; `reference_decode` and `reference_sequence` are
 * written whole by `TritonModelRepository`, configuration included.
 */
tasks.register<JavaExec>("exportTritonExamples") {
    group = "tlaloc"
    description = "Write the Triton backend's example StableHLO models to -PoutDir"
    val tools = kotlin.jvm().compilations.getByName("tools")
    dependsOn(tools.compileTaskProvider)
    classpath(tools.output.allOutputs, tools.runtimeDependencyFiles)
    mainClass.set("io.tlaloc.maestro.serving.ExportTritonExamplesKt")
    argumentProviders.add(
        CommandLineArgumentProvider {
            listOf(
                (project.findProperty("outDir") as String?)
                    ?: rootProject.layout.projectDirectory.dir("triton/examples").asFile.absolutePath,
            )
        },
    )
}

/**
 * GSM8K over an OpenAI endpoint (triton/openai_server.py), by the rules of vLLM's eval:
 *
 *     ./gradlew :maestro:servedGsm8k --args="http://localhost:8100 <model> <dir with train.jsonl, test.jsonl> <results file> [questions] [concurrency]"
 */
tasks.register<JavaExec>("servedGsm8k") {
    group = "tlaloc"
    description = "GSM8K accuracy of a served model over its OpenAI endpoint"
    val tools = kotlin.jvm().compilations.getByName("tools")
    dependsOn(tools.compileTaskProvider)
    classpath(tools.output.allOutputs, tools.runtimeDependencyFiles)
    mainClass.set("io.tlaloc.maestro.serving.ServedGsm8kKt")
}

/**
 * `servedChatEval`: a reasoning model's MATH-500 or GSM8K accuracy over a chat endpoint
 * (ServedChatEval.kt), the same harness against Tlaloc's endpoint and vLLM's.
 *
 *     ./gradlew :maestro:servedChatEval --args="http://localhost:8100 <model> math500 <test.jsonl> <results> [questions] [concurrency] [maxTokens] [sampling]"
 */
tasks.register<JavaExec>("servedChatEval") {
    group = "tlaloc"
    description = "MATH-500 or GSM8K accuracy of a served reasoning model over its chat endpoint"
    val tools = kotlin.jvm().compilations.getByName("tools")
    dependsOn(tools.compileTaskProvider)
    classpath(tools.output.allOutputs, tools.runtimeDependencyFiles)
    mainClass.set("io.tlaloc.maestro.serving.ServedChatEvalKt")
}

/**
 * `servedSloBench`: goodput at a latency target for a decoupled model served by Triton
 * (ServedSloBench.kt). A concurrency ladder, closed loop, against p99 time-per-token and
 * time-to-first-token targets; the arithmetic is [io.tlaloc.maestro.serving.SloBench], pinned
 * by SloBenchTest without a server. Options are `key=value` after the two required arguments:
 *
 *     ./gradlew :maestro:servedSloBench --args="localhost:8001 twil http=localhost:8000 concurrency=1,2,4 rounds=2 promptTokens=128 maxNew=32 mode=step json=build/slo/twil.json"
 *
 * `mode` is `step` (a request per token, the default) or `stream` (one request a turn,
 * streamed per step). `responseTimeoutMs` (default 120000) raises the per-response wait
 * for long prompts whose prefill outlasts it. To sweep a knob that needs a server restart,
 * start the server per value with triton/run_server.sh and run this task once per value;
 * `compare=<json,...>` reads several results back and recommends a setting without touching a server.
 */
tasks.register<JavaExec>("servedSloBench") {
    group = "tlaloc"
    description = "Goodput at a latency target of a Triton-served Tlaloc model"
    val tools = kotlin.jvm().compilations.getByName("tools")
    dependsOn(tools.compileTaskProvider)
    classpath(tools.output.allOutputs, tools.runtimeDependencyFiles)
    mainClass.set("io.tlaloc.maestro.serving.ServedSloBenchKt")
}

tasks.register<JavaExec>("qwen4Bench") {
    group = "tlaloc"
    description = "Benchmark a Triton-served Qwen4 model (prose/code/math, TTFT, AL, concurrency) over Kotlin TritonClient"
    val tools = kotlin.jvm().compilations.getByName("tools")
    dependsOn(tools.compileTaskProvider)
    classpath(tools.output.allOutputs, tools.runtimeDependencyFiles)
    mainClass.set("io.tlaloc.maestro.serving.Qwen4BenchKt")
}

tasks.register<JavaExec>("visualizeModel") {
    group = "tlaloc"
    description = "Break a Tlaloc serving artifact and Nsight .sqlite profiles into kernels and generate an interactive HTML visualizer"
    val tools = kotlin.jvm().compilations.getByName("tools")
    dependsOn(tools.compileTaskProvider)
    classpath(tools.output.allOutputs, tools.runtimeDependencyFiles)
    workingDir = rootProject.projectDir
    mainClass.set("io.tlaloc.maestro.serving.VisualizeModelKt")
}

/**
 * `exportTritonModel`: write a serving artifact into a Triton model repository
 * for the `tlaloc` backend (triton/README.md).
 *
 *     ./gradlew :maestro:exportTritonModel -PartifactDir=/abs/artifact \
 *         -PoutDir=/abs/model_repository [-PmodelName=tinyllama] [-PkvMode=sequence|client] \
 *         [-PmaxSequenceIdleMicros=60000000] [-PmaxQueueDelayMicros=1000] [-Pdecoupled=true]
 *         [-PmaxRequestMicros=3600000000] [-PcohortWaitMicros=2000]
 *
 * The artifact comes from [exportServingArtifact] or [exportLlamaServingArtifact].
 * Its files are hard-linked into `<outDir>/<modelName>/1/` when both are on one
 * file system and copied otherwise, and `config.pbtxt` is generated from the
 * manifest.
 *
 * `-PcohortWaitMicros` writes the backend's `cohort_wait_microseconds`: the most a
 * batch waits for the sequences that decoded in the previous one. Left unset, the
 * backend's own default (20000) applies and config.pbtxt does not name it. Set it
 * from a measurement, not a guess — `:maestro:servedSloBench` sweeps it, and the
 * useful value scales with the model's decode step (see SERVING_ARCHITECTURE.md §6:
 * 2000 for Qwen3-0.6B at ~12 ms a step, 20000 for TwIL-8B at ~85 ms).
 */
tasks.register<JavaExec>("exportTritonModel") {
    group = "tlaloc"
    description = "Write a serving artifact (-PartifactDir) as a Triton model in -PoutDir"
    val tools = kotlin.jvm().compilations.getByName("tools")
    dependsOn(tools.compileTaskProvider)
    classpath(tools.output.allOutputs, tools.runtimeDependencyFiles)
    mainClass.set("io.tlaloc.maestro.serving.ExportTritonModelKt")
    argumentProviders.add(
        CommandLineArgumentProvider {
            fun p(name: String) = (project.findProperty(name) as String?) ?: ""
            listOf(
                p("artifactDir").ifBlank {
                    throw GradleException("exportTritonModel needs -PartifactDir=<a serving artifact>")
                },
                p("outDir").ifBlank {
                    throw GradleException("exportTritonModel needs -PoutDir=<a model repository>")
                },
                p("modelName"), p("kvMode"), p("maxSequenceIdleMicros"), p("maxQueueDelayMicros"), p("decoupled"),
                p("maxRequestMicros"), p("cohortWaitMicros"),
            )
        },
    )
}

/**
 * `exportHfServingArtifact` (also registered as `exportLlamaServingArtifact`,
 * its earlier name): write a serving artifact for a real HuggingFace
 * decoder checkpoint of a supported family (Llama, Qwen3, Granite, Muse Glimmer, Qwen3.5, Ripple).
 *
 *     ./gradlew :maestro:exportHfServingArtifact \
 *         -PckptDir=$HOME/.cache/tlaloc-checkpoints/TinyLlama__TinyLlama-1.1B-Chat-v1.0 \
 *         -PoutDir=/tmp/tlaloc-llama-artifact [-PnumLayers=2] [-PmaxBatch=4] \
 *         [-PmaxContext=64] [-PblockSize=16] [-PnumBlocks=64] [-Pprefill=false] \
 *         [-PmodelName=Qwen/Qwen3-0.6B] [-PwindowedKv=false] [-PprefillMaxBatch=1] \
 *         [-PweightDType=bf16] [-PcontextLadder=512,2048,8192] [-PprefillChunk=512] \
 *         [-PweightQuant=int8] [-PstateSlots=8] [-PkvDtype=fp8] [-PmtpDraftTokens=3]
 *         [-PcudaKernels=true] [-PmtpDraftHeadQuant=fp8] [-PheadQuant=nvfp4] [-PmtpDraftVocab=65536+288 (the default with -PmtpDraftHeadQuant=nvfp4; 0: the whole vocabulary)]
 *         [-PstateDtype=bf16 (the Gated DeltaNet recurrent state; default f32)] [-PmtpLayerQuant=none|fp8 (default: as the decoder layers)]
 *         [-PprefillActQuant=experts|projections|all (prefill entries' NVFP4 experts, NVFP4 projections or both quantize their activations: W4A4; nvfp4 is experts)]
 *         [-Psampling=true (speculative entries draw tokens with each request's temperature, top-p, top-k, seed)]
 *         [-PprefillPacked=128,256 (packed prefill entries of that many live tokens, for several short prompts)]
 *         [-PpleTableQuant=nvfp4 (an n-gram memory's tables as NVFP4: Qwen3.8-Flash-Next's 26.8 GiB instead of 95 in bf16)]
 *         [-PmtpVerifyDrafts=3 (with -PmtpDraftTokens=5: verify entries for 3 drafts as well; the backend chooses per batch)]
 *         [-PdraftCkptDir=<a DFlash2 draft's checkpoint> (with -PmtpDraftTokens: the draft replaces an MTP head)]
 *         [-PattentionQuant=none (with -PweightQuant=nvfp4: the attention projections stay in the weight dtype, as Ripple's NVFP4 checkpoint stores them; default fp8)]
 *
 * `-PckptDir` may be a HuggingFace cache snapshot
 * (`~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<rev>`); the
 * model name is then `Qwen/Qwen3-0.6B` unless `-PmodelName` says otherwise.
 * Same classpath rule as [exportServingArtifact]. The heap is raised because
 * the export transposes each Linear host-side and holds a tensor and its
 * transpose at once.
 */
for (exportTaskName in listOf("exportHfServingArtifact", "exportLlamaServingArtifact")) tasks.register<JavaExec>(exportTaskName) {
    group = "tlaloc"
    description = "Write a serving artifact for a real HF Llama, Qwen3, Muse Glimmer, Qwen3.5 or Ripple checkpoint (-PckptDir) to -PoutDir"
    val tools = kotlin.jvm().compilations.getByName("tools")
    dependsOn(tools.compileTaskProvider)
    classpath(tools.output.allOutputs, tools.runtimeDependencyFiles)
    mainClass.set("io.tlaloc.maestro.serving.ExportLlamaServingArtifactKt")
    // -PexportHeap=24g: a quantized head (an NVFP4 checkpoint's lm_head) is widened whole.
    maxHeapSize = (project.findProperty("exportHeap") as String?) ?: "8g"
    // §0.4.503 — `-PexportJdk=<n>`, as on [exportServingArtifact].
    javaLauncher.set(
        javaToolchains.launcherFor {
            languageVersion.set(
                JavaLanguageVersion.of(
                    (project.findProperty("exportJdk") as String?)?.toIntOrNull() ?: 25,
                ),
            )
        },
    )
    argumentProviders.add(
        CommandLineArgumentProvider {
            fun p(name: String) = (project.findProperty(name) as String?) ?: ""
            listOf(
                p("ckptDir").ifBlank {
                    throw GradleException(
                        "$exportTaskName needs -PckptDir=<an HF checkpoint directory>",
                    )
                },
                p("outDir").ifBlank {
                    layout.buildDirectory.dir("llama-serving-artifact").get().asFile.absolutePath
                },
                p("numLayers"), p("maxBatch"), p("maxContext"), p("blockSize"), p("numBlocks"),
                p("prefill"), p("modelName"), p("windowedKv"), p("prefillMaxBatch"),
                p("weightDType"), p("contextLadder"), p("prefillChunk"), p("weightQuant"), p("stateSlots"),
                p("kvDtype"), p("mtpDraftTokens"), p("cudaKernels"), p("mtpDraftHeadQuant"), p("headQuant"), p("mtpDraftVocab"),
                p("stateDtype"), p("mtpLayerQuant"), p("prefillActQuant"), p("sampling"), p("prefillPacked"), p("pleTableQuant"),
                p("mtpVerifyDrafts"), p("draftCkptDir"), p("attentionQuant"),
            )
        },
    )
}
