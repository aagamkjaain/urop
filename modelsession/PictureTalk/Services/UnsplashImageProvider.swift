//
//  UnsplashImageProvider.swift
//  modelsession
//
//  Created by user@89 on 19/11/26.
//

import Foundation

// MARK: - Unsplash API Response Models

struct UnsplashSearchResponse: Codable, Sendable {
    let total: Int
    let totalPages: Int
    let results: [UnsplashPhoto]

    enum CodingKeys: String, CodingKey {
        case total
        case totalPages = "total_pages"
        case results
    }
}

struct UnsplashPhoto: Codable, Sendable {
    let id: String
    let description: String?
    let altDescription: String?
    let urls: UnsplashURLs
    let links: UnsplashLinks
    let user: UnsplashUser

    enum CodingKeys: String, CodingKey {
        case id, description, urls, links, user
        case altDescription = "alt_description"
    }
}

struct UnsplashURLs: Codable, Sendable {
    let regular: String
    let small: String
}

struct UnsplashLinks: Codable, Sendable {
    let html: String
    let downloadLocation: String

    enum CodingKeys: String, CodingKey {
        case html
        case downloadLocation = "download_location"
    }
}

struct UnsplashUser: Codable, Sendable {
    let name: String
    let links: UnsplashUserLinks
}

struct UnsplashUserLinks: Codable, Sendable {
    let html: String
}

// MARK: - Unsplash Provider

nonisolated final class UnsplashImageProvider: ImageProvider, @unchecked Sendable {
    let name = "Unsplash"
    private let cache: ImageCacheStore
    private let keyProvider: @Sendable () -> String

    init(
        cache: ImageCacheStore = .shared,
        keyProvider: @escaping @Sendable () -> String = { APIKeyConfig.unsplashAccessKey }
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

        let accessKey = keyProvider()
        guard !accessKey.isEmpty else {
            throw ImageProviderError.missingAPIKey(provider: name)
        }

        let cacheKey = "unsplash_\(query.lowercased())_p\(page)_\(perPage)"
        if let cached = cache.cachedSearchResults(forKey: cacheKey), !cached.isEmpty {
            return cached
        }

        var components = URLComponents(string: "https://api.unsplash.com/search/photos")!
        components.queryItems = [
            URLQueryItem(name: "query", value: query),
            URLQueryItem(name: "page", value: String(page)),
            URLQueryItem(name: "per_page", value: String(perPage)),
            URLQueryItem(name: "orientation", value: "landscape"),
            URLQueryItem(name: "content_filter", value: "high")
        ]

        var request = URLRequest(url: components.url!)
        request.setValue("Client-ID \(accessKey)", forHTTPHeaderField: "Authorization")
        request.setValue("v1", forHTTPHeaderField: "Accept-Version")

        let (data, _) = try await cache.dataWithBackoff(for: request)
        let decoded = try JSONDecoder().decode(UnsplashSearchResponse.self, from: data)

        let assets: [PhotoAsset] = decoded.results.compactMap { photo in
            guard let regularURL = URL(string: photo.urls.regular),
                  let smallURL = URL(string: photo.urls.small) else {
                return nil
            }
            let alt = (photo.altDescription ?? photo.description ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let asset = PhotoAsset(
                id: "unsplash_\(photo.id)",
                imageURL: regularURL,
                thumbnailURL: smallURL,
                altText: alt.isEmpty ? query : alt,
                tags: SceneFacts.tokenize(query),
                photographer: photo.user.name,
                photographerURL: URL(string: photo.user.links.html),
                providerName: "Unsplash",
                downloadTrackingURL: URL(string: photo.links.downloadLocation)
            )
            return PhotoSafetyFilter.isSafePhoto(asset) ? asset : nil
        }

        if assets.isEmpty {
            throw ImageProviderError.noResults
        }

        cache.saveSearchResults(assets, forKey: cacheKey)
        return assets
    }

    /// Per Unsplash API guidelines, trigger the `download_location` endpoint when a photo is used in a session.
    func trackDownloadIfNeeded(for photo: PhotoAsset) async {
        guard let trackingURL = photo.downloadTrackingURL else { return }
        let accessKey = keyProvider()
        guard !accessKey.isEmpty else { return }

        var request = URLRequest(url: trackingURL)
        request.setValue("Client-ID \(accessKey)", forHTTPHeaderField: "Authorization")
        request.setValue("v1", forHTTPHeaderField: "Accept-Version")
        _ = try? await cache.urlSession.data(for: request)
    }

    func loadImageData(from url: URL) async throws -> Data {
        try await cache.loadImageData(from: url)
    }
}

// MARK: - Composite Provider (Pexels Primary -> Unsplash Fallback)

nonisolated final class CompositeImageProvider: ImageProvider, @unchecked Sendable {
    let name = "Pexels / Unsplash"
    private let primary: any ImageProvider
    private let fallback: any ImageProvider

    init(
        primary: any ImageProvider = PexelsImageProvider(),
        fallback: any ImageProvider = UnsplashImageProvider()
    ) {
        self.primary = primary
        self.fallback = fallback
    }

    var isConfigured: Bool {
        primary.isConfigured || fallback.isConfigured
    }

    func searchPhotos(query: String, page: Int = 1, perPage: Int = 10) async throws -> [PhotoAsset] {
        if primary.isConfigured {
            do {
                return try await primary.searchPhotos(query: query, page: page, perPage: perPage)
            } catch {
                if fallback.isConfigured {
                    return try await fallback.searchPhotos(query: query, page: page, perPage: perPage)
                }
                throw error
            }
        } else if fallback.isConfigured {
            return try await fallback.searchPhotos(query: query, page: page, perPage: perPage)
        } else {
            throw ImageProviderError.missingAPIKey(provider: "Pexels")
        }
    }

    func trackDownloadIfNeeded(for photo: PhotoAsset) async {
        if photo.providerName == fallback.name {
            await fallback.trackDownloadIfNeeded(for: photo)
        } else {
            await primary.trackDownloadIfNeeded(for: photo)
        }
    }

    func loadImageData(from url: URL) async throws -> Data {
        try await primary.loadImageData(from: url)
    }
}
