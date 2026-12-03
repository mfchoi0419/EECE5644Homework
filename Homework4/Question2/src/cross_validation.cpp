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
        throw std::invalid_argument(
            "At least two folds are required.");
    }
}

std::vector<Fold> CrossValidator::split(
    const FeatureDataset& data) const 
{
    if (data.size() < k_)
    {
        throw std::invalid_argument(
            "Insufficient data for cross-validation.");
    }

    FeatureDataset shuffledData = data;

    std::mt19937 rng(seed_);

    std::shuffle(
        shuffledData.begin(),
        shuffledData.end(),
        rng 
    );

    const std::size_t N = shuffledData.size();

    std::vector<Fold> folds;

    folds.reserve(k_);

    for (std::size_t i = 0; i < k_; ++i)
    {
        const std::size_t start = i * N / k_;

        const std::size_t end = (i + 1) * N / k_;

        Fold fold;

        fold.validation.reserve(end - start);

        fold.training.reserve(N - (end - start));

        for (std::size_t j = 0; j < N; ++j)
        {
            if (j >= start && j < end)
            {
                fold.validation.push_back(
                    shuffledData[j] 
                );
            }
            else
            {
                fold.training.push_back(
                    shuffledData[j] 
                );
            }
        }

        folds.push_back(std::move(fold));
    }

    return folds;
}

