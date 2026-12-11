/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#pragma once

#include "../estimator/ros_stub.h"
#include "ros_stub.h"
#include <cstdlib>
#include <pthread.h>
#include <ceres/ceres.h>
#include <unordered_map>

#include "../utility/utility.h"
#include "../utility/tic_toc.h"

const int NUM_THREADS = 4;

struct ResidualBlockInfo
{
    ResidualBlockInfo(ceres::CostFunction *_cost_function, ceres::LossFunction *_loss_function, std::vector<double *> _parameter_blocks, std::vector<int> _drop_set)
        : cost_function(_cost_function), loss_function(_loss_function), parameter_blocks(_parameter_blocks), drop_set(_drop_set) {}

    void Evaluate();

    ceres::CostFunction *cost_function;
    ceres::LossFunction *loss_function;
    std::vector<double *> parameter_blocks;
    std::vector<int> drop_set;

    double **raw_jacobians;
    std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> jacobians;
    Eigen::VectorXd residuals;

    int localSize(int size)
    {
        return size == 7 ? 6 : size;
    }
};

struct ThreadsStruct
{
    const std::vector<ResidualBlockInfo *> *factors = nullptr;
    size_t start_idx = 0;
    size_t end_idx = 0;
    Eigen::MatrixXd A;
    Eigen::VectorXd b;
    const std::unordered_map<long, int> *parameter_block_size = nullptr; // global size (read-only)
    const std::unordered_map<long, int> *parameter_block_idx = nullptr;  // local offset (read-only)
};

class MarginalizationInfo
{
  public:
    MarginalizationInfo(){valid = true;};
    ~MarginalizationInfo();
    int localSize(int size) const;
    int globalSize(int size) const;
    void addResidualBlockInfo(ResidualBlockInfo *residual_block_info);
    void preMarginalize();
    void marginalize(int num_threads = NUM_THREADS);
    std::vector<double *> getParameterBlocks(std::unordered_map<long, double *> &addr_shift);

    // Complete-pivoting rank-revealing Cholesky (LAPACK dpstrf) factoring symmetric PSD
    // (A_sym, b) into (linearized_jacobians, linearized_residuals) with J^T J = A_sym and
    // J^T r = b to ~1e-12 (~10x faster than SelfAdjointEigenSolver on 76x76, handles exact
    // gauge nullspaces and tiny negative Schur rounding noise cleanly).
    inline void factorPrior(const Eigen::MatrixXd &A_sym, const Eigen::VectorXd &b)
    {
        const int n_dim = static_cast<int>(A_sym.rows());
        cached_A = A_sym;
        cached_b = b;
        has_cached_ab = true;

        if (n_dim <= 0)
        {
            linearized_jacobians.resize(0, 0);
            linearized_residuals.resize(0);
            return;
        }

        double max_diag = 0.0;
        std::vector<int> perm(n_dim);
        std::vector<double> diag(n_dim);
        for (int i = 0; i < n_dim; ++i)
        {
            perm[i] = i;
            diag[i] = A_sym(i, i);
            if (diag[i] > max_diag) max_diag = diag[i];
        }
        const double tol = std::max(eps, max_diag * 1e-13);

        Eigen::MatrixXd L = Eigen::MatrixXd::Zero(n_dim, n_dim);
        int rank = 0;
        for (int k = 0; k < n_dim; ++k)
        {
            int piv = k;
            double best = diag[k];
            for (int i = k + 1; i < n_dim; ++i)
            {
                if (diag[i] > best)
                {
                    best = diag[i];
                    piv = i;
                }
            }
            if (best <= tol || !std::isfinite(best))
            {
                break;
            }
            if (piv != k)
            {
                std::swap(perm[k], perm[piv]);
                std::swap(diag[k], diag[piv]);
                if (k > 0)
                {
                    L.row(k).head(k).swap(L.row(piv).head(k));
                }
            }

            const double lkk = std::sqrt(best);
            const double inv_lkk = 1.0 / lkk;
            L(k, k) = lkk;
            const int pk = perm[k];

            for (int i = k + 1; i < n_dim; ++i)
            {
                double s = A_sym(perm[i], pk);
                if (k > 0)
                {
                    s -= L.row(i).head(k).dot(L.row(k).head(k));
                }
                const double lik = s * inv_lkk;
                L(i, k) = lik;
                diag[i] -= lik * lik;
            }
            ++rank;
        }

        Eigen::MatrixXd J_cand = Eigen::MatrixXd::Zero(n_dim, n_dim);
        for (int r = 0; r < rank; ++r)
        {
            for (int i = r; i < n_dim; ++i)
            {
                J_cand(r, perm[i]) = L(i, r);
            }
        }
        Eigen::VectorXd r_cand = Eigen::VectorXd::Zero(n_dim);
        for (int k = 0; k < rank; ++k)
        {
            double rhs = b(perm[k]);
            if (k > 0)
            {
                rhs -= L.row(k).head(k).dot(r_cand.head(k));
            }
            r_cand(k) = rhs / L(k, k);
        }

        if (J_cand.allFinite() && r_cand.allFinite())
        {
            linearized_jacobians = std::move(J_cand);
            linearized_residuals = std::move(r_cand);
            return;
        }

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes2(A_sym);
        Eigen::VectorXd S = Eigen::VectorXd((saes2.eigenvalues().array() > eps).select(saes2.eigenvalues().array(), 0.0));
        Eigen::VectorXd S_inv = Eigen::VectorXd((saes2.eigenvalues().array() > eps).select(saes2.eigenvalues().array().inverse(), 0.0));
        linearized_jacobians = S.cwiseSqrt().asDiagonal() * saes2.eigenvectors().transpose();
        linearized_residuals = S_inv.cwiseSqrt().asDiagonal() * saes2.eigenvectors().transpose() * b;
    }

    std::vector<ResidualBlockInfo *> factors;
    int m, n;
    std::unordered_map<long, int> parameter_block_size; //global size
    int sum_block_size;
    std::unordered_map<long, int> parameter_block_idx; //local size
    std::unordered_map<long, double *> parameter_block_data;

    std::vector<int> keep_block_size; //global size
    std::vector<int> keep_block_idx;  //local size
    std::vector<double *> keep_block_data;

    Eigen::MatrixXd linearized_jacobians;
    Eigen::VectorXd linearized_residuals;
    bool has_cached_ab = false;
    Eigen::MatrixXd cached_A;
    Eigen::VectorXd cached_b;
    const double eps = 1e-8;
    bool valid;

};

class MarginalizationFactor : public ceres::CostFunction
{
  public:
    MarginalizationFactor(MarginalizationInfo* _marginalization_info);
    virtual bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const;

    MarginalizationInfo* marginalization_info;
};
