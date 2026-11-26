#pragma once

#include <vector>
#include <random>
#include <string>
#include <iostream>

struct Sample
{
    double x1;
    double x2;
    int label;
};

using Dataset = std::vector<Sample>;

class DataGenerator
{
public:
    explicit DataGenerator(unsigned int seed = 42);

    Dataset generate(std::size_t count);

private:
    std::mt19937 rng_;
};

void printDatasetSummary(const Dataset& dataset);

void exportDataset(
    const Dataset& dataset,
    const std::string& filename
);