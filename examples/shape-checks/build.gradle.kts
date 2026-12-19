import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    kotlin("jvm") version "2.4.20"
    // Puts the Tlaloc K2 compiler plugin on every compilation in this project, including `shapeError`.
    id("io.github.pedronahum.tlaloc") version "0.1.0-alpha06"
    application
}

kotlin {
    jvmToolchain(25)

    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_21)
    }
}

java {
    sourceCompatibility = JavaVersion.VERSION_21
    targetCompatibility = JavaVersion.VERSION_21
}

sourceSets {
    // A source set that is SUPPOSED to fail to compile. Nothing depends on it, so `run`
    // and `build` stay green; `./gradlew -p examples/shape-checks shapeError` compiles
    // it on purpose to show every compile-time check firing at once.
    create("shapeError")
}

dependencies {
    implementation(platform("io.github.pedronahum:tlaloc-bom:0.1.0-alpha06"))
    implementation("io.github.pedronahum:tlaloc-core")
    implementation("io.github.pedronahum:tlaloc-ir")
    implementation("io.github.pedronahum:tlaloc-autograd")

    "shapeErrorImplementation"(platform("io.github.pedronahum:tlaloc-bom:0.1.0-alpha06"))
    "shapeErrorImplementation"("io.github.pedronahum:tlaloc-core")
    "shapeErrorImplementation"("io.github.pedronahum:tlaloc-ir")
    "shapeErrorImplementation"("io.github.pedronahum:tlaloc-autograd")
}

application {
    mainClass.set("MainKt")
}

tasks.named<JavaExec>("run") {
    systemProperty(
        "tlaloc.example.shapeErrorSource",
        layout.projectDirectory.file("src/shapeError/kotlin/ShapeError.kt").asFile.absolutePath,
    )
}

/**
 * Compile the deliberately-broken source set. THIS TASK IS MEANT TO FAIL:
 * a green build here would mean Tlaloc had stopped catching these shape bugs.
 */
tasks.register("shapeError") {
    group = "verification"
    description = "Compile a file with five compile-time shape errors. Expected to FAIL."
    dependsOn("compileShapeErrorKotlin")
    doLast {
        throw GradleException(
            "compileShapeErrorKotlin SUCCEEDED — it was supposed to fail. " +
                "Tlaloc did not reject the shape errors in src/shapeError/kotlin/ShapeError.kt.",
        )
    }
}
