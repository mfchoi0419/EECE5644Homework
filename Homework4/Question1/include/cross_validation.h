#pragma once

#include "dataset.h"

#include <vector>
#include <cstddef>

struct Fold
{
    Dataset training;
    Dataset validation;
};

class CrossValidator
{
public:
    explicit CrossValidator(
        std::size_t k = 10,
        unsigned int seed = 42
    );

    std::vector<Fold> split(const Dataset& data) const;

private:
    std::size_t k_;
    unsigned int seed_;
};