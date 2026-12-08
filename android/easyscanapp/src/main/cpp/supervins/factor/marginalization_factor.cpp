/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "marginalization_factor.h"

void ResidualBlockInfo::Evaluate()
{
    residuals.resize(cost_function->num_residuals());

    std::vector<int> block_sizes = cost_function->parameter_block_sizes();
    raw_jacobians = new double *[block_sizes.size()];
    jacobians.resize(block_sizes.size());

    for (int i = 0; i < static_cast<int>(block_sizes.size()); i++)
    {
        jacobians[i].resize(cost_function->num_residuals(), block_sizes[i]);
        raw_jacobians[i] = jacobians[i].data();
        //dim += block_sizes[i] == 7 ? 6 : block_sizes[i];
    }
    cost_function->Evaluate(parameter_blocks.data(), residuals.data(), raw_jacobians);

    //std::vector<int> tmp_idx(block_sizes.size());
    //Eigen::MatrixXd tmp(dim, dim);
    //for (int i = 0; i < static_cast<int>(parameter_blocks.size()); i++)
    //{
    //    int size_i = localSize(block_sizes[i]);
    //    Eigen::MatrixXd jacobian_i = jacobians[i].leftCols(size_i);
    //    for (int j = 0, sub_idx = 0; j < static_cast<int>(parameter_blocks.size()); sub_idx += block_sizes[j] == 7 ? 6 : block_sizes[j], j++)
    //    {
    //        int size_j = localSize(block_sizes[j]);
    //        Eigen::MatrixXd jacobian_j = jacobians[j].leftCols(size_j);
    //        tmp_idx[j] = sub_idx;
    //        tmp.block(tmp_idx[i], tmp_idx[j], size_i, size_j) = jacobian_i.transpose() * jacobian_j;
    //    }
    //}
    //Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes(tmp);
    //std::cout << saes.eigenvalues() << std::endl;
    //ROS_ASSERT(saes.eigenvalues().minCoeff() >= -1e-6);

    if (loss_function)
    {
        double residual_scaling_, alpha_sq_norm_;

        double sq_norm, rho[3];

        sq_norm = residuals.squaredNorm();
        loss_function->Evaluate(sq_norm, rho);
        //printf("sq_norm: %f, rho[0]: %f, rho[1]: %f, rho[2]: %f\n", sq_norm, rho[0], rho[1], rho[2]);

        double sqrt_rho1_ = sqrt(rho[1]);

        if ((sq_norm == 0.0) || (rho[2] <= 0.0))
        {
            residual_scaling_ = sqrt_rho1_;
            alpha_sq_norm_ = 0.0;
        }
        else
        {
            const double D = 1.0 + 2.0 * sq_norm * rho[2] / rho[1];
            const double alpha = 1.0 - sqrt(D);
            residual_scaling_ = sqrt_rho1_ / (1 - alpha);
            alpha_sq_norm_ = alpha / sq_norm;
        }

        for (int i = 0; i < static_cast<int>(parameter_blocks.size()); i++)
        {
            jacobians[i] = sqrt_rho1_ * (jacobians[i] - alpha_sq_norm_ * residuals * (residuals.transpose() * jacobians[i]));
        }

        residuals *= residual_scaling_;
    }
}

MarginalizationInfo::~MarginalizationInfo()
{
    //ROS_WARN("release marginlizationinfo");
    
    for (auto it = parameter_block_data.begin(); it != parameter_block_data.end(); ++it)
        delete it->second;

    for (int i = 0; i < (int)factors.size(); i++)
    {

        delete[] factors[i]->raw_jacobians;
        
        delete factors[i]->cost_function;

        delete factors[i];
    }
}

void MarginalizationInfo::addResidualBlockInfo(ResidualBlockInfo *residual_block_info)
{
    factors.emplace_back(residual_block_info);

    std::vector<double *> &parameter_blocks = residual_block_info->parameter_blocks;
    std::vector<int> parameter_block_sizes = residual_block_info->cost_function->parameter_block_sizes();

    for (int i = 0; i < static_cast<int>(residual_block_info->parameter_blocks.size()); i++)
    {
        double *addr = parameter_blocks[i];
        int size = parameter_block_sizes[i];
        parameter_block_size[reinterpret_cast<long>(addr)] = size;
    }

    for (int i = 0; i < static_cast<int>(residual_block_info->drop_set.size()); i++)
    {
        double *addr = parameter_blocks[residual_block_info->drop_set[i]];
        parameter_block_idx[reinterpret_cast<long>(addr)] = 0;
    }
}

void MarginalizationInfo::preMarginalize()
{
    for (auto it : factors)
    {
        it->Evaluate();

        std::vector<int> block_sizes = it->cost_function->parameter_block_sizes();
        for (int i = 0; i < static_cast<int>(block_sizes.size()); i++)
        {
            long addr = reinterpret_cast<long>(it->parameter_blocks[i]);
            int size = block_sizes[i];
            if (parameter_block_data.find(addr) == parameter_block_data.end())
            {
                double *data = new double[size];
                memcpy(data, it->parameter_blocks[i], sizeof(double) * size);
                parameter_block_data[addr] = data;
            }
        }
    }
}

int MarginalizationInfo::localSize(int size) const
{
    return size == 7 ? 6 : size;
}

int MarginalizationInfo::globalSize(int size) const
{
    return size == 6 ? 7 : size;
}

static void accumulateFactorRange(
    const std::vector<ResidualBlockInfo *> &factors,
    size_t start_idx,
    size_t end_idx,
    const std::unordered_map<long, int> &block_size,
    const std::unordered_map<long, int> &block_idx,
    Eigen::MatrixXd &A,
    Eigen::VectorXd &b)
{
    for (size_t f = start_idx; f < end_idx; ++f)
    {
        ResidualBlockInfo *it = factors[f];
        const int nb = static_cast<int>(it->parameter_blocks.size());
        int idxs[8];
        int sizes[8];
        std::vector<int> idxs_dyn, sizes_dyn;
        int *idx_arr = idxs;
        int *size_arr = sizes;
        if (nb > 8)
        {
            idxs_dyn.resize(nb);
            sizes_dyn.resize(nb);
            idx_arr = idxs_dyn.data();
            size_arr = sizes_dyn.data();
        }
        for (int i = 0; i < nb; ++i)
        {
            const long key = reinterpret_cast<long>(it->parameter_blocks[i]);
            idx_arr[i] = block_idx.at(key);
            int sz = block_size.at(key);
            size_arr[i] = (sz == 7) ? 6 : sz;
        }
        for (int i = 0; i < nb; ++i)
        {
            const int idx_i = idx_arr[i];
            const int size_i = size_arr[i];
            const auto J_i = it->jacobians[i].leftCols(size_i);
            for (int j = i; j < nb; ++j)
            {
                const int idx_j = idx_arr[j];
                const int size_j = size_arr[j];
                const auto J_j = it->jacobians[j].leftCols(size_j);
                if (i == j)
                {
                    A.block(idx_i, idx_j, size_i, size_j).noalias() += J_i.transpose() * J_j;
                }
                else
                {
                    A.block(idx_i, idx_j, size_i, size_j).noalias() += J_i.transpose() * J_j;
                    A.block(idx_j, idx_i, size_j, size_i) = A.block(idx_i, idx_j, size_i, size_j).transpose();
                }
            }
            b.segment(idx_i, size_i).noalias() += J_i.transpose() * it->residuals;
        }
    }
}

void* ThreadsConstructA(void* threadsstruct)
{
    ThreadsStruct* p = static_cast<ThreadsStruct*>(threadsstruct);
    accumulateFactorRange(*p->factors, p->start_idx, p->end_idx,
                          *p->parameter_block_size, *p->parameter_block_idx,
                          p->A, p->b);
    return threadsstruct;
}

void MarginalizationInfo::marginalize(int num_threads)
{
    // Partition dropped variables into scalar feature blocks [0 .. m_f) followed by
    // pose/speed-bias blocks [m_f .. m), so exact diagonal-feature Schur elimination
    // collapses Amm eigendecomposition from ~(100+15)x(100+15) down to 15x15.
    int pos = 0;
    for (auto &it : parameter_block_idx)
    {
        const int sz = localSize(parameter_block_size[it.first]);
        if (sz == 1)
        {
            it.second = pos;
            pos += sz;
        }
    }
    const int m_f = pos;
    for (auto &it : parameter_block_idx)
    {
        const int sz = localSize(parameter_block_size[it.first]);
        if (sz != 1)
        {
            it.second = pos;
            pos += sz;
        }
    }

    m = pos;

    for (const auto &it : parameter_block_size)
    {
        if (parameter_block_idx.find(it.first) == parameter_block_idx.end())
        {
            parameter_block_idx[it.first] = pos;
            pos += localSize(it.second);
        }
    }

    n = pos - m;
    //ROS_INFO("marginalization, pos: %d, m: %d, n: %d, size: %d", pos, m, n, (int)parameter_block_idx.size());
    if (m == 0)
    {
        valid = false;
        printf("unstable tracking...\n");
        return;
    }

    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(pos, pos);
    Eigen::VectorXd b = Eigen::VectorXd::Zero(pos);

    const int use_threads = std::max(1, std::min(4, num_threads));
    if (use_threads > 1 && factors.size() >= 64)
    {
        // Calling thread accumulates slice 0 directly into A/b while (use_threads - 1) workers
        // accumulate the remaining slices in parallel.
        const int n_workers = use_threads - 1;
        std::vector<ThreadsStruct> workers(static_cast<size_t>(n_workers));
        std::vector<pthread_t> tids(static_cast<size_t>(n_workers));
        std::vector<bool> launched(static_cast<size_t>(n_workers), false);
        const size_t total_f = factors.size();
        const size_t slice0_end = total_f / static_cast<size_t>(use_threads);

        for (int w = 0; w < n_workers; ++w)
        {
            const size_t s = (total_f * static_cast<size_t>(w + 1)) / static_cast<size_t>(use_threads);
            const size_t e = (total_f * static_cast<size_t>(w + 2)) / static_cast<size_t>(use_threads);
            workers[w].factors = &factors;
            workers[w].start_idx = s;
            workers[w].end_idx = e;
            workers[w].A = Eigen::MatrixXd::Zero(pos, pos);
            workers[w].b = Eigen::VectorXd::Zero(pos);
            workers[w].parameter_block_size = &parameter_block_size;
            workers[w].parameter_block_idx = &parameter_block_idx;
            if (pthread_create(&tids[w], NULL, ThreadsConstructA, static_cast<void *>(&workers[w])) == 0)
            {
                launched[w] = true;
            }
        }

        accumulateFactorRange(factors, 0, slice0_end, parameter_block_size, parameter_block_idx, A, b);

        for (int w = 0; w < n_workers; ++w)
        {
            if (launched[w])
            {
                pthread_join(tids[w], NULL);
                A += workers[w].A;
                b += workers[w].b;
            }
            else
            {
                accumulateFactorRange(factors, workers[w].start_idx, workers[w].end_idx,
                                      parameter_block_size, parameter_block_idx, A, b);
            }
        }
    }
    else
    {
        accumulateFactorRange(factors, 0, factors.size(), parameter_block_size, parameter_block_idx, A, b);
    }

    // Verify dropped scalar block A[0..m_f, 0..m_f] is strictly diagonal (always true for
    // feature inverse depths in VINS-Fusion). If so, apply exact two-step Schur complement:
    // sparse rank-1 elimination of all m_f features, then tiny m_p x m_p (<=15x15) eigensolve.
    bool diag_f = (m_f > 0);
    for (int r = 0; r < m_f && diag_f; ++r)
    {
        for (int c = r + 1; c < m_f; ++c)
        {
            if (std::abs(A(r, c)) > 1e-12 || std::abs(A(c, r)) > 1e-12)
            {
                diag_f = false;
                break;
            }
        }
    }

    if (diag_f)
    {
        const int m_p = m - m_f;
        const int rem = m_p + n;
        Eigen::MatrixXd A_rem = 0.5 * (A.block(m_f, m_f, rem, rem) + A.block(m_f, m_f, rem, rem).transpose());
        Eigen::VectorXd b_rem = b.segment(m_f, rem);

        std::vector<int> nz_idx;
        std::vector<double> nz_val;
        nz_idx.reserve(rem);
        nz_val.reserve(rem);
        for (int k = 0; k < m_f; ++k)
        {
            const double dk = A(k, k);
            if (dk <= eps) continue;
            const double inv_dk = 1.0 / dk;
            const double bk = b(k);
            nz_idx.clear();
            nz_val.clear();
            for (int i = 0; i < rem; ++i)
            {
                const double v = 0.5 * (A(m_f + i, k) + A(k, m_f + i));
                if (v != 0.0)
                {
                    nz_idx.push_back(i);
                    nz_val.push_back(v);
                }
            }
            const size_t nnz = nz_idx.size();
            for (size_t a = 0; a < nnz; ++a)
            {
                const int ia = nz_idx[a];
                const double va_inv = nz_val[a] * inv_dk;
                b_rem(ia) -= va_inv * bk;
                A_rem(ia, ia) -= va_inv * nz_val[a];
                for (size_t c = a + 1; c < nnz; ++c)
                {
                    const int ic = nz_idx[c];
                    const double delta = va_inv * nz_val[c];
                    A_rem(ia, ic) -= delta;
                    A_rem(ic, ia) -= delta;
                }
            }
        }

        if (m_p > 0)
        {
            Eigen::MatrixXd Amm_p = 0.5 * (A_rem.block(0, 0, m_p, m_p) + A_rem.block(0, 0, m_p, m_p).transpose());
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes(Amm_p);
            Eigen::MatrixXd Amm_p_inv = saes.eigenvectors() *
                Eigen::VectorXd((saes.eigenvalues().array() > eps).select(saes.eigenvalues().array().inverse(), 0)).asDiagonal() *
                saes.eigenvectors().transpose();
            Eigen::VectorXd bmm_p = b_rem.segment(0, m_p);
            Eigen::MatrixXd Amr_p = A_rem.block(0, m_p, m_p, n);
            Eigen::MatrixXd Arm_p = A_rem.block(m_p, 0, n, m_p);
            Eigen::MatrixXd Arr_p = A_rem.block(m_p, m_p, n, n);
            Eigen::VectorXd brr_p = b_rem.segment(m_p, n);
            A = Arr_p - Arm_p * Amm_p_inv * Amr_p;
            b = brr_p - Arm_p * Amm_p_inv * bmm_p;
        }
        else
        {
            A = std::move(A_rem);
            b = std::move(b_rem);
        }
    }
    else
    {
        Eigen::MatrixXd Amm = 0.5 * (A.block(0, 0, m, m) + A.block(0, 0, m, m).transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes(Amm);
        Eigen::MatrixXd Amm_inv = saes.eigenvectors() *
            Eigen::VectorXd((saes.eigenvalues().array() > eps).select(saes.eigenvalues().array().inverse(), 0)).asDiagonal() *
            saes.eigenvectors().transpose();

        Eigen::VectorXd bmm = b.segment(0, m);
        Eigen::MatrixXd Amr = A.block(0, m, m, n);
        Eigen::MatrixXd Arm = A.block(m, 0, n, m);
        Eigen::MatrixXd Arr = A.block(m, m, n, n);
        Eigen::VectorXd brr = b.segment(m, n);
        A = Arr - Arm * Amm_inv * Amr;
        b = brr - Arm * Amm_inv * bmm;
    }

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes2(0.5 * (A + A.transpose()));
    Eigen::VectorXd S = Eigen::VectorXd((saes2.eigenvalues().array() > eps).select(saes2.eigenvalues().array(), 0));
    Eigen::VectorXd S_inv = Eigen::VectorXd((saes2.eigenvalues().array() > eps).select(saes2.eigenvalues().array().inverse(), 0));

    Eigen::VectorXd S_sqrt = S.cwiseSqrt();
    Eigen::VectorXd S_inv_sqrt = S_inv.cwiseSqrt();

    linearized_jacobians = S_sqrt.asDiagonal() * saes2.eigenvectors().transpose();
    linearized_residuals = S_inv_sqrt.asDiagonal() * saes2.eigenvectors().transpose() * b;
    //std::cout << A << std::endl
    //          << std::endl;
    //std::cout << linearized_jacobians << std::endl;
    //printf("error2: %f %f\n", (linearized_jacobians.transpose() * linearized_jacobians - A).sum(),
    //      (linearized_jacobians.transpose() * linearized_residuals - b).sum());
}

std::vector<double *> MarginalizationInfo::getParameterBlocks(std::unordered_map<long, double *> &addr_shift)
{
    std::vector<double *> keep_block_addr;
    keep_block_size.clear();
    keep_block_idx.clear();
    keep_block_data.clear();

    for (const auto &it : parameter_block_idx)
    {
        if (it.second >= m)
        {
            keep_block_size.push_back(parameter_block_size[it.first]);
            keep_block_idx.push_back(parameter_block_idx[it.first]);
            keep_block_data.push_back(parameter_block_data[it.first]);
            keep_block_addr.push_back(addr_shift[it.first]);
        }
    }
    sum_block_size = std::accumulate(std::begin(keep_block_size), std::end(keep_block_size), 0);

    return keep_block_addr;
}

MarginalizationFactor::MarginalizationFactor(MarginalizationInfo* _marginalization_info):marginalization_info(_marginalization_info)
{
    int cnt = 0;
    for (auto it : marginalization_info->keep_block_size)
    {
        mutable_parameter_block_sizes()->push_back(it);
        cnt += it;
    }
    //printf("residual size: %d, %d\n", cnt, n);
    set_num_residuals(marginalization_info->n);
};

bool MarginalizationFactor::Evaluate(double const *const *parameters, double *residuals, double **jacobians) const
{
    //printf("internal addr,%d, %d\n", (int)parameter_block_sizes().size(), num_residuals());
    //for (int i = 0; i < static_cast<int>(keep_block_size.size()); i++)
    //{
    //    //printf("unsigned %x\n", reinterpret_cast<unsigned long>(parameters[i]));
    //    //printf("signed %x\n", reinterpret_cast<long>(parameters[i]));
    //printf("jacobian %x\n", reinterpret_cast<long>(jacobians));
    //printf("residual %x\n", reinterpret_cast<long>(residuals));
    //}
    int n = marginalization_info->n;
    int m = marginalization_info->m;
    Eigen::VectorXd dx(n);
    for (int i = 0; i < static_cast<int>(marginalization_info->keep_block_size.size()); i++)
    {
        int size = marginalization_info->keep_block_size[i];
        int idx = marginalization_info->keep_block_idx[i] - m;
        Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(parameters[i], size);
        Eigen::VectorXd x0 = Eigen::Map<const Eigen::VectorXd>(marginalization_info->keep_block_data[i], size);
        if (size != 7)
            dx.segment(idx, size) = x - x0;
        else
        {
            dx.segment<3>(idx + 0) = x.head<3>() - x0.head<3>();
            dx.segment<3>(idx + 3) = 2.0 * Utility::positify(Eigen::Quaterniond(x0(6), x0(3), x0(4), x0(5)).inverse() * Eigen::Quaterniond(x(6), x(3), x(4), x(5))).vec();
            if (!((Eigen::Quaterniond(x0(6), x0(3), x0(4), x0(5)).inverse() * Eigen::Quaterniond(x(6), x(3), x(4), x(5))).w() >= 0))
            {
                dx.segment<3>(idx + 3) = 2.0 * -Utility::positify(Eigen::Quaterniond(x0(6), x0(3), x0(4), x0(5)).inverse() * Eigen::Quaterniond(x(6), x(3), x(4), x(5))).vec();
            }
        }
    }
    Eigen::Map<Eigen::VectorXd>(residuals, n) = marginalization_info->linearized_residuals + marginalization_info->linearized_jacobians * dx;
    if (jacobians)
    {

        for (int i = 0; i < static_cast<int>(marginalization_info->keep_block_size.size()); i++)
        {
            if (jacobians[i])
            {
                int size = marginalization_info->keep_block_size[i], local_size = marginalization_info->localSize(size);
                int idx = marginalization_info->keep_block_idx[i] - m;
                Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> jacobian(jacobians[i], n, size);
                jacobian.setZero();
                jacobian.leftCols(local_size) = marginalization_info->linearized_jacobians.middleCols(idx, local_size);
            }
        }
    }
    return true;
}
