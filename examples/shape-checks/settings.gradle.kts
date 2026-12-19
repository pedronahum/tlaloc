// Standalone Gradle build resolving Tlaloc from mavenLocal, the same way a consumer project does.
// Run from the repo root:
//   ./gradlew publishToMavenLocal -x test
//   ./gradlew -p examples/shape-checks run
//   ./gradlew -p examples/shape-checks shapeError
rootProject.name = "tlaloc-shape-checks"

pluginManagement {
    repositories {
        mavenLocal()
        gradlePluginPortal()
        mavenCentral()
    }
}

dependencyResolutionManagement {
    repositories {
        mavenLocal()
        mavenCentral()
    }
}
