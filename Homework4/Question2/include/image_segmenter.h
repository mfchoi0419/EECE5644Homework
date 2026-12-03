#pragma once

#include "image_loader.h"
#include "gmm.h"

#include <vector>
#include <string>
#include <cstddef>

class ImageSegmenter
{
public:
    static std::vector<int> assignLabels(
        const FeatureDataset& data,
        const GaussianMixtureModel& model
    );

    static cv::Mat createGrayscaleSegmentation(
        const std::vector<int>& labels,
        int rows,
        int cols,
        std::size_t numComponents 
    );

    static void saveSegmentation(
        const cv::Mat& image,
        const std::string& filename
    );

    static void createComparison(
        const std::string& originalFilename,
        const cv::Mat& segmentedImage,
        const std::string& outputFilename 
    );

    static void printComponentCounts(
        const std::vector<int>& labels,
        std::size_t numComponents 
    );
};