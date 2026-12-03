#pragma once

#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <vector>
#include <string>

constexpr int FEATURE_DIMENSION = 5;

using FeatureVector = 
    Eigen::Matrix<double, FEATURE_DIMENSION, 1>;

using FeatureDataset = 
    std::vector<FeatureVector>;

class ImageLoader
{
public:
    explicit ImageLoader(const std::string& filename);

    void resize(double scale);

    FeatureDataset extractFeatures() const;

    int getRows() const;

    int getCols() const;

    void printSummary() const;

    void saveImage(const std::string& filename) const;

private:
    cv::Mat image_;
};