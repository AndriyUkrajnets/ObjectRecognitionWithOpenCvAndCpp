#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

int main(int argc, char* argv[])
{
    const std::string imagePath = argc > 1 ? argv[1] : "images/coins.jpg";
    cv::Mat image = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (image.empty())
    {
        std::cerr << "Could not load image: " << imagePath << std::endl;
        return 1;
    }

    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    // Suppress the engraved details while keeping the outer rims visible.
    cv::GaussianBlur(gray, gray, cv::Size(11, 11), 2, 2);

    cv::Mat edges;
    cv::Canny(gray, edges, 55, 140);

    std::vector<cv::Vec3f> coins;
    // In this image coins are roughly 85-190 pixels across. Restricting the
    // radius and requiring stronger edge evidence rejects most inner details.
    constexpr double accumulatorThreshold = 62.0;
    constexpr int minimumCoinRadius = 42;
    constexpr int maximumCoinRadius = 100;
    const double minimumCenterDistance = gray.rows * 0.11;
    cv::HoughCircles(gray, coins, cv::HOUGH_GRADIENT, 1.2,
        minimumCenterDistance, 120, accumulatorThreshold,
        minimumCoinRadius, maximumCoinRadius);

    // HoughCircles can return circles on circular lettering and background
    // stones. Keep candidates only when edge pixels support a substantial
    // part of the proposed outer rim.
    std::vector<cv::Vec3f> supportedCoins;
    constexpr int circumferenceSamples = 180;
    constexpr double minimumEdgeSupport = 0.38;
    for (const cv::Vec3f& candidate : coins)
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
                if (x >= 0 && x < edges.cols && y >= 0 && y < edges.rows && edges.at<uchar>(y, x) != 0)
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

    // Keep one estimate from each strongly overlapping group.
    std::sort(supportedCoins.begin(), supportedCoins.end(), [](const cv::Vec3f& left, const cv::Vec3f& right)
    {
        return left[2] > right[2];
    });
    std::vector<cv::Vec3f> filteredCoins;
    for (const cv::Vec3f& candidate : supportedCoins)
    {
        bool duplicate = false;
        for (const cv::Vec3f& accepted : filteredCoins)
        {
            const double dx = candidate[0] - accepted[0];
            const double dy = candidate[1] - accepted[1];
            const double distance = std::sqrt(dx * dx + dy * dy);
            const double smallerRadius = std::min(candidate[2], accepted[2]);
            const double radiusRatio = smallerRadius / std::max(candidate[2], accepted[2]);
            if (radiusRatio > 0.72 && distance < 0.9 * (candidate[2] + accepted[2]))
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

    for (const cv::Vec3f& coin : filteredCoins)
    {
        const cv::Point center(cvRound(coin[0]), cvRound(coin[1]));
        const int radius = cvRound(coin[2]);
        cv::circle(image, center, radius, cv::Scalar(0, 255, 0), 2);
        cv::circle(image, center, 2, cv::Scalar(0, 0, 255), cv::FILLED);
    }

    std::cout << "Coins found: " << filteredCoins.size() << std::endl;
    cv::imshow("Coin detection", image);
    cv::waitKey(0);
    return 0;
}
