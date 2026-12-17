#include "CoinDetector.h"

#include <algorithm>
#include <cmath>
#include <iostream>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

bool CoinDetector::process(const std::string& imagePath, cv::Mat& image,
    std::vector<cv::Vec3f>& detectedCoins)
{
    if (!loadImage(imagePath, image))
    {
        return false;
    }

    cv::Mat gray = preprocessImage(image);
    cv::Mat edges;
    cv::Canny(gray, edges, 55, 140);

    std::vector<cv::Vec3f> candidates = detectCircleCandidates(gray);
    std::vector<cv::Vec3f> supportedCoins = filterByEdgeSupport(candidates, edges);
    detectedCoins = removeDuplicates(supportedCoins);
    drawDetections(image, detectedCoins);
    return true;
}

bool CoinDetector::loadImage(const std::string& imagePath, cv::Mat& image) const
{
    image = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (image.empty())
    {
        std::cerr << "Could not load image: " << imagePath << std::endl;
        return false;
    }
    return true;
}

cv::Mat CoinDetector::preprocessImage(const cv::Mat& image) const
{
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, cv::Size(11, 11), 2, 2);
    return gray;
}

std::vector<cv::Vec3f> CoinDetector::detectCircleCandidates(const cv::Mat& gray) const
{
    std::vector<cv::Vec3f> candidates;
    constexpr double accumulatorThreshold = 62.0;
    constexpr int minimumCoinRadius = 42;
    constexpr int maximumCoinRadius = 100;
    const double minimumCenterDistance = gray.rows * 0.11;

    cv::HoughCircles(gray, candidates, cv::HOUGH_GRADIENT, 1.2,
        minimumCenterDistance, 120, accumulatorThreshold,
        minimumCoinRadius, maximumCoinRadius);
    return candidates;
}

std::vector<cv::Vec3f> CoinDetector::filterByEdgeSupport(
    const std::vector<cv::Vec3f>& candidates,
    const cv::Mat& edges) const
{
    std::vector<cv::Vec3f> supportedCoins;
    constexpr int circumferenceSamples = 180;
    constexpr double minimumEdgeSupport = 0.38;

    for (const cv::Vec3f& candidate : candidates)
    {
        const double cx = candidate[0];
        const double cy = candidate[1];
        const double radius = candidate[2];
        int supportedSamples = 0;

        for (int i = 0; i < circumferenceSamples; ++i)
        {
            const double angle = 2.0 * CV_PI * i / circumferenceSamples;
            bool hasEdge = false;
            for (int offset = -3; offset <= 3; ++offset)
            {
                const int x = cvRound(cx + (radius + offset) * std::cos(angle));
                const int y = cvRound(cy + (radius + offset) * std::sin(angle));
                if (x >= 0 && x < edges.cols && y >= 0 && y < edges.rows &&
                    edges.at<uchar>(y, x) != 0)
                {
                    hasEdge = true;
                    break;
                }
            }
            supportedSamples += hasEdge ? 1 : 0;
        }

        if (static_cast<double>(supportedSamples) / circumferenceSamples >= minimumEdgeSupport)
        {
            supportedCoins.push_back(candidate);
        }
    }
    return supportedCoins;
}

std::vector<cv::Vec3f> CoinDetector::removeDuplicates(
    std::vector<cv::Vec3f> candidates) const
{
    std::sort(candidates.begin(), candidates.end(),
        [](const cv::Vec3f& left, const cv::Vec3f& right)
        {
            return left[2] > right[2];
        });

    std::vector<cv::Vec3f> filteredCoins;
    for (const cv::Vec3f& candidate : candidates)
    {
        bool duplicate = false;
        for (const cv::Vec3f& accepted : filteredCoins)
        {
            const double dx = candidate[0] - accepted[0];
            const double dy = candidate[1] - accepted[1];
            const double distance = std::sqrt(dx * dx + dy * dy);
            const double smallerRadius = std::min(candidate[2], accepted[2]);
            const double radiusRatio =
                smallerRadius / std::max(candidate[2], accepted[2]);

            if (radiusRatio > 0.72 &&
                distance < 0.9 * (candidate[2] + accepted[2]))
            {
                duplicate = true;
                break;
            }
        }

        if (!duplicate)
        {
            filteredCoins.push_back(candidate);
        }
    }
    return filteredCoins;
}

void CoinDetector::drawDetections(cv::Mat& image,
    const std::vector<cv::Vec3f>& coins) const
{
    for (const cv::Vec3f& coin : coins)
    {
        const cv::Point center(cvRound(coin[0]), cvRound(coin[1]));
        const int radius = cvRound(coin[2]);
        cv::circle(image, center, radius, cv::Scalar(0, 255, 0), 2);
        cv::circle(image, center, 2, cv::Scalar(0, 0, 255), cv::FILLED);
    }
}
