//
//  PexelsImageProvider.swift
//  modelsession
//
//  Created by user@89 on 19/11/26.
//

import Foundation

// MARK: - Pexels API Response Models

struct PexelsSearchResponse: Codable, Sendable {
    let page: Int
    let perPage: Int
    let totalResults: Int
    let photos: [PexelsPhoto]

    enum CodingKeys: String, CodingKey {
        case page
        case perPage = "per_page"
        case totalResults = "total_results"
        case photos
    }
}

struct PexelsPhoto: Codable, Sendable {
    let id: Int
    let width: Int
    let height: Int
    let url: String
    let photographer: String
    let photographerURL: String
    let alt: String?
    let src: PexelsPhotoSrc

    enum CodingKeys: String, CodingKey {
        case id, width, height, url, photographer, alt, src
        case photographerURL = "photographer_url"
    }
}

struct PexelsPhotoSrc: Codable, Sendable {
    let original: String
    let large2x: String
    let large: String
    let medium: String
    let small: String
}

// MARK: - Pexels Provider

nonisolated final class PexelsImageProvider: ImageProvider, @unchecked Sendable {
    let name = "Pexels"
    private let cache: ImageCacheStore
    private let keyProvider: @Sendable () -> String

    init(
        cache: ImageCacheStore = .shared,
        keyProvider: @escaping @Sendable () -> String = { APIKeyConfig.pexelsAPIKey }
    ) {
        self.cache = cache
        self.keyProvider = keyProvider
    }

    var isConfigured: Bool {
        !keyProvider().isEmpty
    }

    func searchPhotos(query: String, page: Int = 1, perPage: Int = 10) async throws -> [PhotoAsset] {
        guard PhotoSafetyFilter.isSafeQuery(query) else {
            throw ImageProviderError.unsafeQueryOrContent
        }

        let apiKey = keyProvider()
        guard !apiKey.isEmpty else {
            throw ImageProviderError.missingAPIKey(provider: name)
        }

        let cacheKey = "pexels_\(query.lowercased())_p\(page)_\(perPage)"
        if let cached = cache.cachedSearchResults(forKey: cacheKey), !cached.isEmpty {
            return cached
        }

        var components = URLComponents(string: "https://api.pexels.com/v1/search")!
        components.queryItems = [
            URLQueryItem(name: "query", value: query),
            URLQueryItem(name: "page", value: String(page)),
            URLQueryItem(name: "per_page", value: String(perPage)),
            URLQueryItem(name: "orientation", value: "landscape")
        ]

        var request = URLRequest(url: components.url!)
        request.setValue(apiKey, forHTTPHeaderField: "Authorization")

        let (data, _) = try await cache.dataWithBackoff(for: request)
        let decoded = try JSONDecoder().decode(PexelsSearchResponse.self, from: data)

        let assets: [PhotoAsset] = decoded.photos.compactMap { photo in
            guard let largeURL = URL(string: photo.src.large),
                  let thumbURL = URL(string: photo.src.medium) else {
                return nil
            }
            let alt = (photo.alt ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let asset = PhotoAsset(
                id: "pexels_\(photo.id)",
                imageURL: largeURL,
                thumbnailURL: thumbURL,
                altText: alt.isEmpty ? query : alt,
                tags: SceneFacts.tokenize(query),
                photographer: photo.photographer,
                photographerURL: URL(string: photo.photographerURL),
                providerName: "Pexels",
                downloadTrackingURL: nil
            )
            return PhotoSafetyFilter.isSafePhoto(asset) ? asset : nil
        }

        if assets.isEmpty {
            throw ImageProviderError.noResults
        }

        cache.saveSearchResults(assets, forKey: cacheKey)
        return assets
    }

    func trackDownloadIfNeeded(for photo: PhotoAsset) async {
        // Pexels does not require a download tracking ping.
    }

    func loadImageData(from url: URL) async throws -> Data {
        try await cache.loadImageData(from: url)
    }
}
