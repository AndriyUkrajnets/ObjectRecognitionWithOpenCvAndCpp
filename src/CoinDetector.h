#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

class CoinDetector
{
public:
    bool process(const std::string& imagePath, cv::Mat& image,
        std::vector<cv::Vec3f>& detectedCoins);

private:
    bool loadImage(const std::string& imagePath, cv::Mat& image) const;
    cv::Mat preprocessImage(const cv::Mat& image) const;
    std::vector<cv::Vec3f> detectCircleCandidates(const cv::Mat& gray) const;
    std::vector<cv::Vec3f> filterByEdgeSupport(
        const std::vector<cv::Vec3f>& candidates,
        const cv::Mat& edges,
        const cv::Mat& gradientX,
        const cv::Mat& gradientY,
        double minimumEdgeSupport,
        double minimumRadialAlignment) const;
    std::vector<cv::Vec3f> removeDuplicates(
        std::vector<cv::Vec3f> candidates) const;
    void drawDetections(cv::Mat& image,
        const std::vector<cv::Vec3f>& coins) const;
};
