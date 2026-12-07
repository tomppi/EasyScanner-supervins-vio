import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

/** One version for both the packaged runtime and the headers/libs Rust links against. */
val opencvVersion = "4.14.0"
val ndkVersionPinned = "28.2.13676358"
/** Android API level the Rust core is compiled for (= minSdk). */
val rustApi = 29

val rustAbis = (findProperty("easyscanner.abis") as String? ?: "arm64-v8a")
    .split(",").map { it.trim() }.filter { it.isNotEmpty() }
val abiTriples = mapOf(
    "arm64-v8a" to "aarch64-linux-android",
)

val localProps = Properties().apply {
    rootProject.file("local.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) }
}

val keystoreProps = Properties().apply {
    rootProject.file("../keystore.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) }
}

fun signingProp(envKey: String, propKey: String): String? =
    System.getenv(envKey)?.takeIf { it.isNotBlank() }
        ?: keystoreProps.getProperty(propKey)?.takeIf { it.isNotBlank() }

val releaseKeystorePath = signingProp("KEYSTORE_PATH", "storeFile")
val releaseStorePassword = signingProp("KEYSTORE_PASSWORD", "storePassword")
val releaseKeyAlias = signingProp("KEY_ALIAS", "keyAlias")
val releaseKeyPassword = signingProp("KEY_PASSWORD", "keyPassword")
val hasReleaseSigning = !releaseKeystorePath.isNullOrBlank() &&
    !releaseStorePassword.isNullOrBlank() &&
    !releaseKeyAlias.isNullOrBlank() &&
    !releaseKeyPassword.isNullOrBlank()

android {
    namespace = "com.rawmechatronics.easyscanner.app"
    compileSdk = 36
    ndkVersion = ndkVersionPinned

    defaultConfig {
        applicationId = "com.rawmechatronics.easyscanner"
        minSdk = rustApi
        targetSdk = 36
        versionCode = 16
        versionName = "1.3.0"
        ndk { abiFilters += rustAbis }
    }

    signingConfigs {
        if (hasReleaseSigning) {
            create("release") {
                storeFile = file(releaseKeystorePath!!)
                storePassword = releaseStorePassword
                keyAlias = releaseKeyAlias
                keyPassword = releaseKeyPassword
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = if (hasReleaseSigning) {
                signingConfigs.getByName("release")
            } else {
                // Installable without a release keystore for local builds and forks.
                signingConfigs.getByName("debug")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
            pickFirsts += setOf("**/libc++_shared.so")
            keepDebugSymbols += setOf(
                // Hexagon DSP ELF skeletons (v68..v81) must not be processed by aarch64 llvm-strip.
                "**/libQnnHtpV*Skel.so",
                "**/libc++_shared.so",
            )
        }
        resources {
            excludes += listOf("META-INF/LICENSE*", "META-INF/NOTICE*")
        }
    }

    sourceSets["main"].jniLibs.srcDir(layout.buildDirectory.get().asFile.resolve("rustJniLibs"))
}

kotlin {
    jvmToolchain(17)
}

/** The OpenCV AAR itself, for the headers and per-ABI .so the Rust core links to. */
val opencvAar: Configuration by configurations.creating

dependencies {
    implementation(project(":easyscanapp"))
    implementation(project(":splatproto"))

    implementation("org.opencv:opencv:$opencvVersion")
    opencvAar("org.opencv:opencv:$opencvVersion@aar")

    implementation(platform("androidx.compose:compose-bom:2026.06.00"))
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.webkit:webkit:1.16.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")

    testImplementation("junit:junit:4.13.2")
}

// ── Rust core (../core) ─────────────────────────────────────────────────────
val coreDir = rootProject.file("core")
val opencvPrefab = layout.buildDirectory.dir("opencv-prefab")

val extractOpenCvPrefab by tasks.registering(Copy::class) {
    from({ zipTree(opencvAar.singleFile) }) {
        include("prefab/modules/opencv_java4/**")
        eachFile { path = path.removePrefix("prefab/modules/opencv_java4/") }
        includeEmptyDirs = false
    }
    into(opencvPrefab)
}

fun hostTag(): String {
    val os = System.getProperty("os.name").lowercase()
    return when {
        os.contains("win") -> "windows-x86_64"
        os.contains("mac") -> "darwin-x86_64"
        else -> "linux-x86_64"
    }
}

val cargoTasks = rustAbis.map { abi ->
    val triple = abiTriples[abi] ?: error("no Rust target for ABI $abi")
    tasks.register<Exec>("cargoBuild-$abi") {
        group = "rust"
        description = "Build the EasyScanner Rust core for $abi"
        dependsOn(extractOpenCvPrefab)
        workingDir = coreDir
        inputs.files(fileTree(coreDir) {
            include("**/*.rs", "**/Cargo.toml", "Cargo.lock")
            exclude("target/**")
        })
        inputs.property("opencv", opencvVersion)
        outputs.file(coreDir.resolve("target/$triple/release/libeasyscanner_core.so"))
        commandLine("cargo", "build", "--release", "--target", triple, "-p", "easyscanner-core")
        doFirst {
            val ndk = androidComponents.sdkComponents.ndkDirectory.get().asFile
            val tc = ndk.resolve("toolchains/llvm/prebuilt/${hostTag()}")
            val win = hostTag().startsWith("windows")
            val exe = if (win) ".exe" else ""
            val clangTarget = "$triple$rustApi"
            val libclang = localProps.getProperty("libclang.dir") ?: System.getenv("LIBCLANG_PATH")
                ?: throw GradleException(
                    "libclang not found: set libclang.dir in local.properties or LIBCLANG_PATH"
                )
            val prefab = opencvPrefab.get().asFile
            val envTriple = triple.replace('-', '_')
            val cargoTriple = envTriple.uppercase()
            fun p(f: File) = f.absolutePath.replace('\\', '/')
            environment("CC_$envTriple", p(tc.resolve("bin/clang$exe")))
            environment("CXX_$envTriple", p(tc.resolve("bin/clang++$exe")))
            environment("AR_$envTriple", p(tc.resolve("bin/llvm-ar$exe")))
            environment("CFLAGS_$envTriple", "--target=$clangTarget")
            environment("CXXFLAGS_$envTriple", "--target=$clangTarget")
            environment("CARGO_TARGET_${cargoTriple}_LINKER", p(tc.resolve("bin/clang$exe")))
            environment("CARGO_TARGET_${cargoTriple}_RUSTFLAGS", "-C link-arg=--target=$clangTarget")
            environment("CLANG_PATH", p(tc.resolve(if (win) "bin/$clangTarget-clang++.cmd" else "bin/$clangTarget-clang++")))
            environment("LIBCLANG_PATH", libclang)
            environment("OPENCV_INCLUDE_PATHS", p(prefab.resolve("include")))
            environment("OPENCV_LINK_PATHS", p(prefab.resolve("libs/android.$abi")))
            environment("OPENCV_LINK_LIBS", "opencv_java4")
            environment("OPENCV_DISABLE_PROBES", "pkg_config,cmake,vcpkg_cmake,vcpkg")
            environment(
                "OPENCV_CLANG_ARGS",
                "--target=$clangTarget --sysroot=${p(tc.resolve("sysroot"))} -resource-dir ${p(tc.resolve("lib/clang").listFiles()!!.first())}",
            )
        }
    }
}

val copyRustLibs by tasks.registering(Copy::class) {
    dependsOn(cargoTasks)
    rustAbis.forEach { abi ->
        from(coreDir.resolve("target/${abiTriples.getValue(abi)}/release/libeasyscanner_core.so")) { into(abi) }
    }
    into(layout.buildDirectory.dir("rustJniLibs"))
}

tasks.named("preBuild") { dependsOn(copyRustLibs) }
