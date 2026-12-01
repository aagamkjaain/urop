//
//  ImageProvider.swift
//  modelsession
//
//  Created by user@89 on 19/11/26.
//

import Foundation

// MARK: - Protocol & Errors

protocol ImageProvider: Sendable {
    var name: String { get }
    var isConfigured: Bool { get }
    func searchPhotos(query: String, page: Int, perPage: Int) async throws -> [PhotoAsset]
    func trackDownloadIfNeeded(for photo: PhotoAsset) async
    func loadImageData(from url: URL) async throws -> Data
}

enum ImageProviderError: LocalizedError {
    case missingAPIKey(provider: String)
    case unsafeQueryOrContent
    case rateLimited(retryAfterSeconds: Int?)
    case invalidResponse(statusCode: Int)
    case noResults

    var errorDescription: String? {
        switch self {
        case .missingAPIKey(let provider):
            return "\(provider) API key is not configured. Add it in Settings or Secrets.xcconfig."
        case .unsafeQueryOrContent:
            return "That search topic isn't suitable for child speech therapy sessions."
        case .rateLimited(let seconds):
            if let seconds {
                return "Image API rate limit reached. Try again in \(seconds)s."
            }
            return "Image API rate limit reached. Please wait a moment."
        case .invalidResponse(let statusCode):
            return "Image server returned HTTP \(statusCode)."
        case .noResults:
            return "No therapy-safe photos found for that topic."
        }
    }
}

// MARK: - API Key Config (xcconfig / Info.plist + Testing Override)

nonisolated enum APIKeyConfig {
    private static let pexelsOverrideKey = "PictureTalk.PexelsAPIKeyOverride"
    private static let unsplashOverrideKey = "PictureTalk.UnsplashAccessKeyOverride"

    /// Reads `PEXELS_API_KEY` from Info.plist (injected via xcconfig) or the in-app testing override.
    /// Production builds should proxy API requests through your own backend server so keys never ship in the client binary.
    static var pexelsAPIKey: String {
        if let override = UserDefaults.standard.string(forKey: pexelsOverrideKey)?.trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty {
            return override
        }
        if let plistKey = Bundle.main.object(forInfoDictionaryKey: "PEXELS_API_KEY") as? String {
            let trimmed = plistKey.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty && !trimmed.hasPrefix("$(") {
                return trimmed
            }
        }
        return ""
    }

    static var unsplashAccessKey: String {
        if let override = UserDefaults.standard.string(forKey: unsplashOverrideKey)?.trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty {
            return override
        }
        if let plistKey = Bundle.main.object(forInfoDictionaryKey: "UNSPLASH_ACCESS_KEY") as? String {
            let trimmed = plistKey.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty && !trimmed.hasPrefix("$(") {
                return trimmed
            }
        }
        return ""
    }

    static func setTestingOverrides(pexels: String?, unsplash: String?) {
        if let pexels {
            UserDefaults.standard.set(pexels.trimmingCharacters(in: .whitespacesAndNewlines), forKey: pexelsOverrideKey)
        }
        if let unsplash {
            UserDefaults.standard.set(unsplash.trimmingCharacters(in: .whitespacesAndNewlines), forKey: unsplashOverrideKey)
        }
    }
}

// MARK: - Safety Filter

nonisolated enum PhotoSafetyFilter {
    private static let blockedTerms: Set<String> = [
        "blood", "injury", "injured", "wound", "hospital", "surgery", "medical", "syringe", "needle",
        "violence", "violent", "weapon", "gun", "knife", "fight", "fighting", "war", "crash",
        "accident", "funeral", "grave", "alcohol", "beer", "wine", "cigarette", "smoking", "vape",
        "bikini", "lingerie", "nude", "naked", "kissing", "romantic", "scary", "horror"
    ]

    static func isSafeQuery(_ query: String) -> Bool {
        let tokens = SceneFacts.tokenize(query)
        return tokens.allSatisfy { !blockedTerms.contains($0) }
    }

    static func isSafePhoto(_ photo: PhotoAsset) -> Bool {
        let combined = ([photo.altText] + photo.tags).joined(separator: " ")
        let tokens = SceneFacts.tokenize(combined)
        return tokens.allSatisfy { !blockedTerms.contains($0) }
    }
}

// MARK: - URLCache + Local Metadata/Image Cache Store

nonisolated final class ImageCacheStore: @unchecked Sendable {
    static let shared = ImageCacheStore()

    let urlSession: URLSession
    private let cacheDirectory: URL

    init() {
        let urlCache = URLCache(
            memoryCapacity: 32 * 1024 * 1024,
            diskCapacity: 128 * 1024 * 1024,
            directory: FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?
                .appendingPathComponent("PictureTalkURLCache")
        )
        let config = URLSessionConfiguration.default
        config.urlCache = urlCache
        config.requestCachePolicy = .returnCacheDataElseLoad
        config.timeoutIntervalForRequest = 15
        self.urlSession = URLSession(configuration: config)

        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        self.cacheDirectory = base.appendingPathComponent("PictureTalkLocalStore", isDirectory: true)
        try? FileManager.default.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
    }

    func cachedSearchResults(forKey key: String) -> [PhotoAsset]? {
        let file = cacheDirectory.appendingPathComponent(sanitizedKey(key) + ".json")
        guard let data = try? Data(contentsOf: file) else { return nil }
        return try? JSONDecoder().decode([PhotoAsset].self, from: data)
    }

    func saveSearchResults(_ photos: [PhotoAsset], forKey key: String) {
        let file = cacheDirectory.appendingPathComponent(sanitizedKey(key) + ".json")
        if let data = try? JSONEncoder().encode(photos) {
            try? data.write(to: file, options: .atomic)
        }
    }

    func loadImageData(from url: URL) async throws -> Data {
        let request = URLRequest(url: url, cachePolicy: .returnCacheDataElseLoad, timeoutInterval: 20)
        let (data, response) = try await urlSession.data(for: request)
        if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw ImageProviderError.invalidResponse(statusCode: http.statusCode)
        }
        return data
    }

    /// Executes an HTTP request with exponential backoff on HTTP 429 rate-limit responses.
    func dataWithBackoff(for request: URLRequest, maxRetries: Int = 2) async throws -> (Data, HTTPURLResponse) {
        var attempt = 0
        var delaySeconds: UInt64 = 1

        while true {
            let (data, response) = try await urlSession.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw ImageProviderError.invalidResponse(statusCode: -1)
            }

            if http.statusCode == 429 {
                let retryAfter = http.value(forHTTPHeaderField: "Retry-After").flatMap(Int.init)
                if attempt >= maxRetries {
                    throw ImageProviderError.rateLimited(retryAfterSeconds: retryAfter)
                }
                let waitSeconds = UInt64(retryAfter ?? Int(delaySeconds))
                try await Task.sleep(nanoseconds: waitSeconds * 1_000_000_000)
                attempt += 1
                delaySeconds *= 2
                continue
            }

            guard (200...299).contains(http.statusCode) else {
                throw ImageProviderError.invalidResponse(statusCode: http.statusCode)
            }

            return (data, http)
        }
    }

    private func sanitizedKey(_ raw: String) -> String {
        let allowed = CharacterSet.alphanumerics
        return raw.unicodeScalars
            .map { allowed.contains($0) ? Character($0) : "_" }
            .reduce(into: "") { $0.append($1) }
    }
}
