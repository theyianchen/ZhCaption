// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LiveTranslatorApp",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "LiveTranslatorApp", targets: ["LiveTranslatorApp"])
    ],
    targets: [
        .executableTarget(
            name: "LiveTranslatorApp",
            path: "Sources/LiveTranslatorApp",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ],
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("CoreAudio"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("Carbon"),
            ]
        )
    ]
)
