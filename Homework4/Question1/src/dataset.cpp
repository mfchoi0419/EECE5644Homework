#include "dataset.h"

#include <cmath>
#include <iostream>
#include <fstream>
#include <stdexcept>

namespace
{
    const double PI = std::acos(-1.0);

    constexpr double radius_negative = 2.0;
    constexpr double radius_positive = 4.0;
    constexpr double sigma = 1.0;
}

DataGenerator::DataGenerator(unsigned int seed)
    : rng_(seed)
{    
}

Dataset DataGenerator::generate(std::size_t count)
{
    Dataset data;
    data.reserve(count);

    std::uniform_int_distribution<int> classDist(0, 1);

    std::uniform_real_distribution<double> angle_dist(-PI, PI);

    std::normal_distribution<double> noise_dist(0.0, sigma);

    for(std::size_t i = 0; i < count; ++i)
    {
        const int label = classDist(rng_) == 0 ? -1 : 1;

        const double radius = label == -1
            ? radius_negative
            : radius_positive;

        const double theta = angle_dist(rng_);

        const double x1 = radius * std::cos(theta) + noise_dist(rng_);
        const double x2 = radius * std::sin(theta) + noise_dist(rng_);

        data.push_back({x1, x2, label});

    }

    return data;
}

void printDatasetSummary(const Dataset& data)
{
    std::size_t negativeCount = 0;
    std::size_t positiveCount = 0;

    for (const auto& sample : data)
    {
        if (sample.label == -1)
        {
            ++negativeCount;
        }
        else
        {
            ++positiveCount;
        }
    }

    std::cout << "Total samples: " << data.size() << '\n';
    std::cout << "Class -1: " << negativeCount << '\n';
    std::cout << "Class +1: " << positiveCount << '\n';
}

void exportDataset(
    const Dataset& data,
    const std::string& filename)
{
    std::ofstream file(filename);
    if (!file.is_open())
    {
        throw std::runtime_error(
                "Cannot open file: " + filename);
    }

    file << "x1,x2,label\n";

    for (const auto& sample : data)
    {
        file << sample.x1 << ','
             << sample.x2 << ','
             << sample.label << '\n';
    }
}