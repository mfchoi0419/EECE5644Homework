#include "image_segmenter.h"

#include <iostream>
#include <stdexcept>
#include <cmath>

std::vector<int> ImageSegmenter::assignLabels(
    const FeatureDataset& data,
    const GaussianMixtureModel& model)
{
    std::vector<int> labels;

    labels.reserve(data.size());

    for (const auto& sample : data)
    {
        labels.push_back(model.predict(sample));
    }

    return labels;
}

cv::Mat ImageSegmenter::createGrayscaleSegmentation(
    const std::vector<int>& labels,
    int rows,
    int cols,
    std::size_t numComponents)
{
    if (rows <= 0 || cols <= 0 ||
        numComponents == 0 ||
        numComponents > 256)
    {
        throw std::invalid_argument(
            "Invalid segmentation configuration.");
    }

    if (labels.size() != 
        static_cast<std::size_t>(rows) * cols)
    {
        throw std::invalid_argument(
            "Label count does not match image dimensions.");
    }

    cv::Mat segmentedImage(
        rows,
        cols,
        CV_8UC1
    );

    for (int row = 0; row < rows; ++row)
    {
        for (int col = 0; col < cols; ++col)
        {
            const std::size_t index = 
                static_cast<std::size_t>(row) * 
                cols + col;

            const int label = labels[index];

            if (label < 0 || 
                static_cast<std::size_t>(label) >=
                    numComponents)
            {
                throw std::runtime_error(
                    "Invalid component label.");
            }

            unsigned char intensity = 0;

            if (numComponents > 1)
            {
                intensity = 
                    static_cast<unsigned char>(
                        std::round(
                            255.0 * label /
                            (numComponents - 1)
                        )
                    );
            }

            segmentedImage.at<unsigned char>(
                row, col
            ) = intensity;
        }
    }

    return segmentedImage;
}

void ImageSegmenter::saveSegmentation(
    const cv::Mat& image,
    const std::string& filename)
{
    if (image.empty())
    {
        throw std::invalid_argument(
            "Cannot save an empty image.");
    }

    if (!cv::imwrite(filename, image))
    {
        throw std::runtime_error(
            "Unable to save segmented image.");
    }
}

void ImageSegmenter::createComparison(
    const std::string& originalFilename,
    const cv::Mat& segmentedImage,
    const std::string& outputFilename)
{
    cv::Mat originalImage = 
        cv::imread(
            originalFilename,
            cv::IMREAD_COLOR 
        );

    if (originalImage.empty() ||
        segmentedImage.empty())
    {
        throw std::runtime_error(
            "Unable to create image comparison.");
    }

    cv::Mat resizedOriginal;

    cv::resize(
        originalImage,
        resizedOriginal,
        segmentedImage.size(),
        0,
        0,
        cv::INTER_AREA
    );

    cv::Mat colorSegmentation;

    cv::cvtColor(
        segmentedImage,
        colorSegmentation,
        cv::COLOR_GRAY2BGR
    );

    cv::Mat comparison;

    cv::hconcat(
        resizedOriginal,
        colorSegmentation,
        comparison
    );

    saveSegmentation(
        comparison,
        outputFilename
    );
}

void ImageSegmenter::printComponentCounts(
    const std::vector<int>& labels,
    std::size_t numComponents)
{
    if (labels.empty() || numComponents == 0)
    {
        throw std::invalid_argument(
            "Invalid component count configuration.");
    }

    std::vector<std::size_t> counts(
        numComponents, 0
    );

    for (const int label : labels)
    {
        if (label < 0 || 
            static_cast<std::size_t>(label) >=
                numComponents)
        {
            throw std::runtime_error(
                "Invalid component label.");
        }

        counts[label]++;
    }

    std::size_t total = 0;

    for (std::size_t k = 0; k < numComponents; ++k)
    {
        const double percentage = 
            100.0 * counts[k] /
            static_cast<double>(labels.size());

        std::cout << "Component " << k + 1
                  << ": " << counts[k]
                  << " pixels ("
                  << percentage << "%)\n";

        total += counts[k];
    }

    std::cout << "Total Assigned Pixels: "
              << total << '\n';
}