#pragma once

#include "image_loader.h"

#include <vector>
#include <cstddef>

struct Fold
{
    FeatureDataset training;
    FeatureDataset validation;
};

class CrossValidator
{
public:
    explicit CrossValidator(
        std::size_t k = 10,
        unsigned int seed = 42
    );

    std::vector<Fold> split(
        const FeatureDataset& data 
    ) const;

private:
    std::size_t k_;

    unsigned int seed_;
};