//
//  SceneAnalyzer.swift
//  modelsession
//
//  Created by user@89 on 19/11/26.
//

import Foundation
import Vision
import UIKit
import CoreGraphics

// MARK: - Pure Mapping Helper (Unit-Testable)

nonisolated enum SceneFactsMapper {
    static let defaultConfidenceThreshold: Float = 0.25

    /// Maps raw Vision observations + provider metadata into `SceneFacts`, filtering out low-confidence labels.
    static func map(
        classificationLabels: [LabeledConfidence],
        animalLabels: [LabeledConfidence],
        humanRectangleCount: Int,
        faceCount: Int,
        poseHints: [String],
        recognizedText: [String],
        dominantColors: [String],
        altText: String,
        tags: [String],
        confidenceThreshold: Float = defaultConfidenceThreshold
    ) -> SceneFacts {
        let filteredObjects = classificationLabels
            .filter { $0.confidence >= confidenceThreshold }
            .sorted { $0.confidence > $1.confidence }
            .prefix(10)
            .map { LabeledConfidence(label: cleanLabel($0.label), confidence: $0.confidence) }

        let filteredAnimals = animalLabels
            .filter { $0.confidence >= confidenceThreshold }
            .sorted { $0.confidence > $1.confidence }
            .prefix(5)
            .map { LabeledConfidence(label: cleanLabel($0.label), confidence: $0.confidence) }

        let peopleCount = max(humanRectangleCount, faceCount)
        let settingGuess = inferSetting(from: filteredObjects.map(\.label) + [altText] + tags)

        return SceneFacts(
            objects: Array(filteredObjects),
            peopleCount: peopleCount,
            animals: Array(filteredAnimals),
            dominantColors: dominantColors,
            settingGuess: settingGuess,
            poseHints: Array(Set(poseHints)).sorted(),
            recognizedText: recognizedText.prefix(5).map { $0 },
            altText: altText,
            tags: tags
        )
    }

    private static func cleanLabel(_ raw: String) -> String {
        raw.replacingOccurrences(of: "_", with: " ").lowercased()
    }

    private static func inferSetting(from candidates: [String]) -> String? {
        let joined = candidates.joined(separator: " ").lowercased()
        let settings: [(keyword: String, label: String)] = [
            ("kitchen", "kitchen"), ("baking", "kitchen"),
            ("playground", "playground"), ("park", "park"),
            ("beach", "beach"), ("ocean", "beach"),
            ("forest", "outdoors"), ("grass", "outdoors"), ("sky", "outdoors"), ("outdoor", "outdoors"),
            ("classroom", "classroom"), ("library", "library"),
            ("living room", "living room"), ("bedroom", "bedroom"), ("indoor", "indoors")
        ]
        for entry in settings where joined.contains(entry.keyword) {
            return entry.label
        }
        return nil
    }
}

// MARK: - On-Device Vision Analyzer

nonisolated final class SceneAnalyzer: @unchecked Sendable {
    func analyze(imageData: Data, photo: PhotoAsset) async throws -> SceneFacts {
        guard let uiImage = UIImage(data: imageData), let cgImage = uiImage.cgImage else {
            return SceneFactsMapper.map(
                classificationLabels: [],
                animalLabels: [],
                humanRectangleCount: 0,
                faceCount: 0,
                poseHints: [],
                recognizedText: [],
                dominantColors: [],
                altText: photo.altText,
                tags: photo.tags
            )
        }

        return await Task.detached(priority: .userInitiated) {
            let classifyRequest = VNClassifyImageRequest()
            let animalRequest = VNRecognizeAnimalsRequest()
            let humanRequest = VNDetectHumanRectanglesRequest()
            humanRequest.upperBodyOnly = false
            let poseRequest = VNDetectHumanBodyPoseRequest()
            let faceRequest = VNDetectFaceRectanglesRequest() // Count only; no face recognition/identification.
            let textRequest = VNRecognizeTextRequest()
            textRequest.recognitionLevel = .fast

            let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
            // Perform each request independently so an unsupported Simulator Vision model
            // (e.g. ANE-backed requests) never aborts the entire scene analysis.
            try? handler.perform([classifyRequest])
            try? handler.perform([animalRequest])
            try? handler.perform([humanRequest])
            try? handler.perform([poseRequest])
            try? handler.perform([faceRequest])
            try? handler.perform([textRequest])

            let classLabels: [LabeledConfidence] = (classifyRequest.results ?? []).map {
                LabeledConfidence(label: $0.identifier, confidence: $0.confidence)
            }

            let animalLabels: [LabeledConfidence] = (animalRequest.results ?? []).flatMap { obs in
                obs.labels.map { LabeledConfidence(label: $0.identifier, confidence: $0.confidence) }
            }

            let humanCount = (humanRequest.results ?? []).count
            let faceCount = (faceRequest.results ?? []).count
            let poseHints = Self.extractPoseHints(from: poseRequest.results ?? [])
            let recognizedText = (textRequest.results ?? [])
                .compactMap { $0.topCandidates(1).first?.string }
                .filter { $0.count >= 2 && $0.count <= 30 }

            let dominantColors = Self.extractDominantColors(from: cgImage)

            return SceneFactsMapper.map(
                classificationLabels: classLabels,
                animalLabels: animalLabels,
                humanRectangleCount: humanCount,
                faceCount: faceCount,
                poseHints: poseHints,
                recognizedText: recognizedText,
                dominantColors: dominantColors,
                altText: photo.altText,
                tags: photo.tags
            )
        }.value
    }

    private static func extractPoseHints(from observations: [VNHumanBodyPoseObservation]) -> [String] {
        var hints: [String] = []
        for obs in observations {
            guard let points = try? obs.recognizedPoints(.all) else { continue }

            // Reaching: wrist higher than shoulder (Vision normalized Y increases upward)
            if let leftWrist = points[.leftWrist], let leftShoulder = points[.leftShoulder],
               leftWrist.confidence > 0.3, leftShoulder.confidence > 0.3,
               leftWrist.location.y > leftShoulder.location.y + 0.05 {
                hints.append("reaching")
            } else if let rightWrist = points[.rightWrist], let rightShoulder = points[.rightShoulder],
                      rightWrist.confidence > 0.3, rightShoulder.confidence > 0.3,
                      rightWrist.location.y > rightShoulder.location.y + 0.05 {
                hints.append("reaching")
            }

            // Sitting vs standing/jumping heuristic from hip-knee-ankle vertical span
            if let hip = points[.root], let ankle = points[.leftAnkle],
               hip.confidence > 0.3, ankle.confidence > 0.3 {
                let verticalSpan = hip.location.y - ankle.location.y
                if verticalSpan < 0.18 {
                    hints.append("sitting")
                } else if ankle.location.y > 0.22 {
                    hints.append("jumping")
                } else {
                    hints.append("standing")
                }
            }
        }
        return hints
    }

    private static func extractDominantColors(from cgImage: CGImage) -> [String] {
        let size = 24
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        guard let context = CGContext(
            data: &pixels,
            width: size,
            height: size,
            bitsPerComponent: 8,
            bytesPerRow: size * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return []
        }

        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: size, height: size))

        var counts: [String: Int] = [:]
        for idx in stride(from: 0, to: pixels.count, by: 4) {
            let r = CGFloat(pixels[idx]) / 255.0
            let g = CGFloat(pixels[idx + 1]) / 255.0
            let b = CGFloat(pixels[idx + 2]) / 255.0
            let name = colorName(r: r, g: g, b: b)
            counts[name, default: 0] += 1
        }

        return counts
            .sorted { $0.value > $1.value }
            .prefix(3)
            .map(\.key)
    }

    private static func colorName(r: CGFloat, g: CGFloat, b: CGFloat) -> String {
        let color = UIColor(red: r, green: g, blue: b, alpha: 1.0)
        var hue: CGFloat = 0
        var sat: CGFloat = 0
        var bri: CGFloat = 0
        color.getHue(&hue, saturation: &sat, brightness: &bri, alpha: nil)

        if bri < 0.18 { return "black" }
        if sat < 0.15 { return bri > 0.8 ? "white" : "gray" }

        let deg = hue * 360.0
        switch deg {
        case 0..<18, 340...360: return "red"
        case 18..<45: return bri < 0.55 ? "brown" : "orange"
        case 45..<68: return "yellow"
        case 68..<165: return "green"
        case 165..<255: return "blue"
        case 255..<340: return "purple"
        default: return "neutral"
        }
    }
}
