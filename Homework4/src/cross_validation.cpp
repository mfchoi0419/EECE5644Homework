#include "cross_validation.h"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <utility>

CrossValidator::CrossValidator(
    std::size_t k,
    unsigned int seed)
    : k_(k), seed_(seed)
{
    if (k_ < 2)
    {
        throw std::invalid_argument("Cross-validation requires at least two folds.");
    }
}

std::vector<Fold> CrossValidator::split(
    const Dataset& data) const
{
    if (data.size() < k_)
    {
        throw std::invalid_argument(
            "Dataset size must be at least the number of folds.");
    }

    Dataset shuffledData = data;

    std::mt19937 rng(seed_);

    std::shuffle(
        shuffledData.begin(),
        shuffledData.end(),
        rng
    );

    std::vector<Fold> folds;
    folds.reserve(k_);

    const std::size_t n = shuffledData.size();

    for (std::size_t i = 0; i < k_; ++i)
    {
        const std::size_t start = i * n / k_;
        const std::size_t end = (i + 1) * n / k_;

        Fold fold;

        fold.validation.reserve(end - start);
        fold.training.reserve(n - (end - start));

        for (std::size_t j = 0; j < n; ++j)
        {
            if (j >= start && j < end)
            {
                fold.validation.push_back(shuffledData[j]);
            }
            else
            {
                fold.training.push_back(shuffledData[j]);
            }
        }

        folds.push_back(std::move(fold));
    }

    return folds;
}
