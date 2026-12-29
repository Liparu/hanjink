plugins { id("com.android.application") }
android {
    namespace = "inkbench"
    compileSdk = 36
    defaultConfig {
        applicationId = "org.inkbench"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1"
    }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    lint { checkReleaseBuilds = false }
}
dependencies { implementation("com.google.mlkit:digital-ink-recognition:19.0.0") }
