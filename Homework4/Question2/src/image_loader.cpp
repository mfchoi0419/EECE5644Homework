#include "image_loader.h"

#include <iostream>
#include <stdexcept>
#include <limits>

ImageLoader::ImageLoader(const std::string& filename)
{
    image_ = cv::imread(filename, cv::IMREAD_COLOR);

    if (image_.empty())
    {
        throw std::runtime_error(
            "Unable to load image: " + filename);
    }
}

void ImageLoader::resize(double scale)
{
    if (scale <= 0.0 || scale > 1.0)
    {
        throw std::invalid_argument(
            "Image scale must be between 0 and 1.");
    }

    if (scale == 1.0)
    {
        return;
    }

    cv::resize(
        image_,
        image_,
        cv::Size(),
        scale,
        scale,
        cv::INTER_AREA
    );
}

FeatureDataset ImageLoader::extractFeatures() const
{
    FeatureDataset data;

    data.reserve(image_.total());

    for (int row = 0; row < image_.rows; ++row)
    {
        for (int col = 0; col < image_.cols; ++col)
        {
            const cv::Vec3b pixel = 
                image_.at<cv::Vec3b>(row, col);

            FeatureVector features;

            features << row,
                        col,
                        pixel[2],
                        pixel[1],
                        pixel[0];
            
            data.push_back(features);
        }
    }

    FeatureVector minimum = 
        FeatureVector::Constant(
            std::numeric_limits<double>::max());
    
    FeatureVector maximum = 
            FeatureVector::Constant(
                std::numeric_limits<double>::lowest());
    
    for (const auto& features : data)
    {
        minimum = minimum.cwiseMin(features);

        maximum = maximum.cwiseMax(features);
    }

    for (auto& features : data)
    {
        for (int j = 0; j < FEATURE_DIMENSION; ++j)
        {
            const double range = 
                maximum(j) - minimum(j);

            if (range > 0.0)
            {
                features(j) = 
                    (features(j) - minimum(j)) / range;
            }
            else
            {
                features(j) = 0.0;
            }
        }
    }

    return data;
}

int ImageLoader::getRows() const
{
    return image_.rows;
}

int ImageLoader::getCols() const
{
    return image_.cols;
}

void ImageLoader::printSummary() const
{
    std::cout << "Image Rows: "
              << image_.rows << '\n';

    std::cout << "Image Columns: "
              << image_.cols << '\n';

    std::cout << "Color Channels: "
              << image_.channels() << '\n';

    std::cout << "Total Pixels: "
              << image_.total() << '\n';

    std::cout << "Feature Dimension: "
              << FEATURE_DIMENSION << '\n';
}

void ImageLoader::saveImage(
    const std::string& filename) const
{
    if (!cv::imwrite(filename, image_))
    {
        throw std::runtime_error(
            "Unable to save image: " + filename);
    }
}