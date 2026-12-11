#include <iostream>
#include <string>
#include <vector>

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
    cv::GaussianBlur(gray, gray, cv::Size(9, 9), 2, 2);

    std::vector<cv::Vec3f> coins;
    cv::HoughCircles(gray, coins, cv::HOUGH_GRADIENT, 1.2,
        static_cast<double>(gray.rows) / 8.0, 100, 30, 0, 0);

    for (const cv::Vec3f& coin : coins)
    {
        const cv::Point center(cvRound(coin[0]), cvRound(coin[1]));
        const int radius = cvRound(coin[2]);
        cv::circle(image, center, radius, cv::Scalar(0, 255, 0), 2);
        cv::circle(image, center, 2, cv::Scalar(0, 0, 255), cv::FILLED);
    }

    std::cout << "Coins found: " << coins.size() << std::endl;
    cv::imshow("Coin detection", image);
    cv::waitKey(0);
    return 0;
}
