plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

android {
    namespace = "com.guansai.baike"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.guansai.baike"
        minSdk = 26
        targetSdk = 35
        versionCode = 100
        versionName = "1.0.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
        debug {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    androidResources {
        // Keep data_bundle.zip uncompressed in APK so extraction is instant & zero extra RAM!
        noCompress += listOf("zip", "npz")
    }

    packaging {
        resources {
            excludes += listOf("META-INF/AL2.0", "META-INF/LGPL2.1")
        }
    }
}

chaquopy {
    defaultConfig {
        version = "3.10"
        val ciPy = System.getenv("CHAQUOPY_BUILD_PYTHON")
        if (!ciPy.isNullOrBlank()) {
            buildPython(ciPy)
        } else {
            val localWinPy = file("../../.venv/Scripts/python.exe")
            if (localWinPy.exists()) {
                buildPython(localWinPy.absolutePath)
            } else {
                buildPython("python3")
            }
        }
        pip {
            install("numpy==1.26.2")
            install("opencv-python-headless==4.5.1.48")
            install("httpx==0.27.2")
            install("requests==2.32.3")
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    // Offline on-device Chinese OCR (replaces Windows WinRT OCR on Android!)
    implementation("com.google.mlkit:text-recognition-chinese:16.0.1")
}
