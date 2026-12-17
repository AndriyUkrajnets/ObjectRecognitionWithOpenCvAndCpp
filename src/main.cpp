#include <iostream>
#include <string>
#include <vector>

#include "CoinDetector.h"
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>

std::string getImagePath(int argc, char* argv[])
{
    return argc > 1 ? argv[1] : "images/coins.jpg";
}

int main(int argc, char* argv[])
{
    CoinDetector detector;
    cv::Mat image;
    std::vector<cv::Vec3f> detectedCoins;

    if (!detector.process(getImagePath(argc, argv), image, detectedCoins))
    {
        return 1;
    }

    std::cout << "Coins found: " << detectedCoins.size() << std::endl;
    cv::imshow("Coin detection", image);
    cv::waitKey(0);
    return 0;
}
