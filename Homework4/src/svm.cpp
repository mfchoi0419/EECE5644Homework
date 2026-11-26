#include "svm.h"

#include <cmath>
#include <algorithm>
#include <stdexcept>

SVMClassifier::SVMClassifier(const SVMConfig& config)
    : config_(config), rng_(42)
{
    if (config_.C <= 0.0 || 
        config_.kernelWidth <= 0.0 ||
        config_.tolerance <= 0.0 ||
        config_.maxPasses <= 0.0 ||
        config_.maxIterations <= 0.0)
    {
        throw std::invalid_argument("Invalid SVM configuration.");
    }
}

double SVMClassifier::kernel(
    const Sample& a,
    const Sample& b) const
{
    const double dx1 = a.x1 - b.x1;
    const double dx2 = a.x2 - b.x2;

    const double distanceSquared = 
        dx1 * dx1 + dx2 * dx2;

    const double variance = 
        config_.kernelWidth * config_.kernelWidth;

    return std::exp(
        -distanceSquared / (2.0 * variance)
    );
}

void SVMClassifier::buildKernelMatrix()
{
    const std::size_t n = trainingData_.size();

    kernelMatrix_.assign(
        n, std::vector<double>(n, 0.0)
    );

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            const double value = kernel(
                trainingData_[i],
                trainingData_[j]
            );

            kernelMatrix_[i][j] = value;
            kernelMatrix_[j][i] = value;
        }
    }
}

double SVMClassifier::trainingDecision(
    std::size_t index) const
{
    double result = bias_;

    for (std::size_t i = 0; i < trainingData_.size(); ++i)
    {
        if (alphas_[i] > 0.0)
        {
            result += alphas_[i] * trainingData_[i].label * kernelMatrix_[i][index];
        }
    }

    return result;
}

bool SVMClassifier::updatePair(
    std::size_t i,
    std::size_t j)
{
    if (i == j)
    {
        return false;
    }

    const double yi = trainingData_[i].label;
    const double yj = trainingData_[j].label;

    const double Ei = trainingDecision(i) - yi;
    const double Ej = trainingDecision(j) - yj;

    const double oldAi = alphas_[i];
    const double oldAj = alphas_[j];

    double L;
    double H;

    if (yi != yj)
    {
        L = std::max(0.0, oldAj - oldAi);
        H = std::min(config_.C, config_.C + oldAj - oldAi);
    }
    else
    {
        L = std::max(0.0, oldAi + oldAj - config_.C);
        H = std::min(config_.C, oldAi + oldAj);
    }

    if (H - L < 1e-12)
    {
        return false;
    }

    const double eta = 
        2.0 * kernelMatrix_[i][j]
        - kernelMatrix_[i][i]
        - kernelMatrix_[j][j];

    if (eta >= -1e-12)
    {
        return false;
    }

    double newAj = oldAj - (yj * (Ei - Ej)) / eta;

    newAj = std::clamp(newAj, L, H);

    if (std::abs(newAj - oldAj) < 1e-5)
    {
        return false;
    }

    const double newAi = oldAi + yi * yj * (oldAj - newAj);

    alphas_[i] = newAi;
    alphas_[j] = newAj;

    const double b1 = 
        bias_ - Ei
        - yi * (newAi - oldAi) * kernelMatrix_[i][i]
        - yj * (newAj - oldAj) * kernelMatrix_[i][j];
    
    const double b2 = 
        bias_ - Ej
        - yi * (newAi - oldAi) * kernelMatrix_[i][j]
        - yj * (newAj - oldAj) * kernelMatrix_[j][j];

    if (newAi > 0.0 && newAi < config_.C)
    {
        bias_ = b1;
    }
    else if (newAj > 0.0 && newAj < config_.C)
    {
        bias_ = b2;
    }
    else
    {
        bias_ = (b1 + b2) / 2.0;
    }

    return true;
}

void SVMClassifier::train(const Dataset& data)
{
    if (data.size() < 2)
    {
        throw std::invalid_argument("Insufficient training samples.");
    }

    trainingData_ = data;

    const std::size_t n = data.size();

    alphas_.assign(n, 0.0);

    bias_ = 0.0;

    rng_.seed(42);

    buildKernelMatrix();

    std::uniform_int_distribution<std::size_t> distribution(0, n - 1);

    int passes = 0;
    int iterations = 0;

    while (passes < config_.maxPasses &&
           iterations < config_.maxIterations)
    {
        int changed = 0;

        for (std::size_t i = 0; i < n; ++i)
        {
            const double yi = trainingData_[i].label;

            const double Ei = trainingDecision(i) - yi;

            const bool violatesKKT = 
                (yi * Ei < -config_.tolerance &&
                 alphas_[i] < config_.C)
                ||
                (yi * Ei > config_.tolerance &&
                 alphas_[i] > 0.0);

            if (violatesKKT)
            {
                const std::size_t start = distribution(rng_);

                for (std::size_t offset = 0; offset < n; ++offset)
                {
                    const std::size_t j = (start + offset) % n;

                    if (updatePair(i, j))
                    {
                        ++changed;
                        break;
                    }
                }
            }
        }

        if (changed == 0)
        {
            ++passes;
        }
        else
        {
            passes = 0;
        }

        ++iterations;
    }
}

double SVMClassifier::decisionFunction(const Sample& sample) const
{
    if (trainingData_.empty())
    {
        throw std::runtime_error("SVM has not been trained.");
    }

    double result = bias_;

    for (std::size_t i = 0; i < trainingData_.size(); ++i)
    {
        if (alphas_[i] > 0.0)
        {
            result += alphas_[i] * trainingData_[i].label * kernel(trainingData_[i], sample);
        }
    }

    return result;
}

int SVMClassifier::predict(const Sample& sample) const
{
    return decisionFunction(sample) >= 0.0 ? 1 : -1;
}

double SVMClassifier::evaluate(const Dataset& data) const
{
    if (data.empty())
    {
        throw std::invalid_argument("Cannot evaluate empty dataset.");
    }

    std::size_t incorrect = 0;

    for (const auto& sample : data)
    {
        if (predict(sample) != sample.label)
        {
            ++incorrect;
        }
    }

    return static_cast<double>(incorrect) / data.size();
}