/*
 * MRCPP, a numerical library based on multiresolution analysis and
 * the multiwavelet basis which provide low-scaling algorithms as well as
 * rigorous error control in numerical computations.
 * Copyright (C) 2021 Stig Rune Jensen, Jonas Juselius, Luca Frediani and contributors.
 *
 * This file is part of MRCPP.
 *
 * MRCPP is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * MRCPP is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with MRCPP.  If not, see <https://www.gnu.org/licenses/>.
 *
 * For information on the complete list of contributors to MRCPP, see:
 * <https://mrcpp.readthedocs.io/>
 */

#include "ConvolutionCalculator.h"
#include "operators/ConvolutionOperator.h"
#include "operators/OperatorState.h"
#include "trees/BandWidth.h"
#include "trees/FunctionNode.h"
#include "trees/OperatorNode.h"
#include "utils/Printer.h"
#include "utils/Timer.h"
#include "utils/math_utils.h"
#include "utils/periodic_utils.h"
#include "utils/tree_utils.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

#ifdef HAVE_BLAS
extern "C" {
#include BLAS_H
}
#endif

using Eigen::MatrixXd;
using Eigen::MatrixXi;

namespace mrcpp {

template <int D, typename T>
ConvolutionCalculator<D, T>::ConvolutionCalculator(double p, ConvolutionOperator<D> &o, FunctionTree<D, T> &f, int depth)
        : maxDepth(depth)
        , prec(p)
        , oper(&o)
        , fTree(&f) {
    if (this->maxDepth > MaxDepth) MSG_ABORT("Beyond MaxDepth");
    if (const char *env = std::getenv("MRCPP_BAND_SUM")) this->useBandSum = (std::atoi(env) != 0);
    if (const char *env = std::getenv("MRCPP_TERM_BATCH")) setTermBatch(std::atoi(env));
    initBandSizes();
    initTimers();
}

template <int D, typename T> ConvolutionCalculator<D, T>::~ConvolutionCalculator() {
    clearTimers();
    this->operStat.flushNodeCounters();
    println(10, this->operStat);
    for (int i = 0; i < this->bandSizes.size(); i++) { delete this->bandSizes[i]; }
}

template <int D, typename T> void ConvolutionCalculator<D, T>::initTimers() {
    int nThreads = mrcpp_get_max_threads();
    for (int i = 0; i < nThreads; i++) {
        this->band_t.push_back(new Timer(false));
        this->calc_t.push_back(new Timer(false));
        this->norm_t.push_back(new Timer(false));
    }
}

template <int D, typename T> void ConvolutionCalculator<D, T>::clearTimers() {
    int nThreads = mrcpp_get_max_threads();
    for (int i = 0; i < nThreads; i++) {
        delete this->band_t[i];
        delete this->calc_t[i];
        delete this->norm_t[i];
    }
    this->band_t.clear();
    this->calc_t.clear();
    this->norm_t.clear();
}

template <int D, typename T> void ConvolutionCalculator<D, T>::printTimers() const {
    int oldprec = Printer::setPrecision(1);
    int nThreads = mrcpp_get_max_threads();
    printout(20, "\n\nthread ");
    for (int i = 0; i < nThreads; i++) printout(20, std::setw(9) << i);
    printout(20, "\nband     ");
    for (int i = 0; i < nThreads; i++) printout(20, this->band_t[i]->elapsed() << "  ");
    printout(20, "\ncalc     ");
    for (int i = 0; i < nThreads; i++) printout(20, this->calc_t[i]->elapsed() << "  ");
    printout(20, "\nnorm     ");
    for (int i = 0; i < nThreads; i++) printout(20, this->norm_t[i]->elapsed() << "  ");
    printout(20, "\n\n");
    Printer::setPrecision(oldprec);
}

/** Initialize the number of nodes formally within the bandwidth of an
 operator. The band size is used for thresholding. */
template <int D, typename T> void ConvolutionCalculator<D, T>::initBandSizes() {
    for (int i = 0; i < this->oper->size(); i++) {
        // IMPORTANT: only 0-th dimension!
        const OperatorTree &oTree = this->oper->getComponent(i, 0);
        const BandWidth &bw = oTree.getBandWidth();
        auto *bsize = new MatrixXi(this->maxDepth, this->nComp2 + 1);
        bsize->setZero();
        for (int j = 0; j < this->maxDepth; j++) { calcBandSizeFactor(*bsize, j, bw); }
        this->bandSizes.push_back(bsize);
    }
}

/** Calculate the number of nodes within the bandwidth
 * of an operator. Currently this routine ignores the fact that
 * there are edges on the world box, and thus over estimates
 * the number of nodes. This is different from the previous version. */
template <int D, typename T> void ConvolutionCalculator<D, T>::calcBandSizeFactor(MatrixXi &bs, int depth, const BandWidth &bw) {
    for (int gt = 0; gt < this->nComp; gt++) {
        for (int ft = 0; ft < this->nComp; ft++) {
            int k = gt * this->nComp + ft;
            int totNodes = 1;
            for (int i = 0; i < D; i++) {
                int oIdx = 2 * ((gt >> i) & 1) + ((ft >> i) & 1);
                int width = bw.getWidth(depth, oIdx);
                if (width < 0) {
                    bs(depth, k) = 0;
                    continue;
                }
                totNodes *= 2 * width + 1;
            }
            bs(depth, k) = totNodes * this->nComp2;
        }
    }
    bs(depth, this->nComp2) = bs.row(depth).maxCoeff();
}

/** Return a vector of nodes in F affected by O, given a node in G */
template <int D, typename T> MWNodeVector<D, T> *ConvolutionCalculator<D, T>::makeOperBand(const MWNode<D, T> &gNode, std::vector<NodeIndex<D>> &idx_band) {
    auto *band = new MWNodeVector<D, T>;

    int o_depth = gNode.getScale() - this->oper->getOperatorRoot();
    int g_depth = gNode.getDepth();
    int width = this->oper->getMaxBandWidth(o_depth);

    bool periodic = gNode.getMWTree().isPeriodic();
    int reach = this->oper->getOperatorReach();

    if (width >= 0) {
        const NodeBox<D, T> &fWorld = this->fTree->getRootBox();
        const NodeIndex<D> &cIdx = fWorld.getCornerIndex();
        const NodeIndex<D> &gIdx = gNode.getNodeIndex();

        int nbox[D];
        int scale = gNode.getScale();
        NodeIndex<D> sIdx(scale); // start index
        NodeIndex<D> eIdx(scale); // end index
        for (int i = 0; i < D; i++) {
            sIdx[i] = gIdx[i] - width;
            eIdx[i] = gIdx[i] + width;
            // We need to consider the world borders
            int nboxes = fWorld.size(i) * (1 << o_depth);
            int c_i = cIdx[i] * (1 << o_depth);
            if (not periodic) {
                if (sIdx[i] < c_i) sIdx[i] = c_i;
                if (eIdx[i] > c_i + nboxes - 1) eIdx[i] = c_i + nboxes - 1;
            } else {
                if (sIdx[i] < c_i * reach) sIdx[i] = c_i * reach;
                if (eIdx[i] > (c_i + nboxes) * reach - 1) eIdx[i] = (c_i + nboxes) * reach - 1;
            }
            nbox[i] = eIdx[i] - sIdx[i] + 1;
        }

        fillOperBand(band, idx_band, sIdx, nbox, D - 1);
    }
    return band;
}

/** Recursively retrieve all reachable f-nodes within the bandwidth. */
template <int D, typename T> void ConvolutionCalculator<D, T>::fillOperBand(MWNodeVector<D, T> *band, std::vector<NodeIndex<D>> &idx_band, NodeIndex<D> &idx, const int *nbox, int dim) {
    int l_start = idx[dim];
    for (int j = 0; j < nbox[dim]; j++) {
        // Recurse until dim == 0
        if (dim > 0) {
            fillOperBand(band, idx_band, idx, nbox, dim - 1);
            idx[dim]++;
            continue;
        }
        if (not manipulateOperator) {
            MWNode<D, T> &fNode = this->fTree->getNode(idx);
            idx_band.push_back(idx);
            band->push_back(&fNode);

        } else {
            const auto oper_scale = this->oper->getOperatorRoot();
            if (oper_scale == 0) {
                if (periodic::in_unit_cell<D>(idx) and onUnitcell) {
                    MWNode<D, T> &fNode = this->fTree->getNode(idx);
                    idx_band.push_back(idx);
                    band->push_back(&fNode);
                }
                if (not periodic::in_unit_cell<D>(idx) and not onUnitcell) {
                    MWNode<D, T> &fNode = this->fTree->getNode(idx);
                    idx_band.push_back(idx);
                    band->push_back(&fNode);
                }
            } else if (oper_scale < 0) {
                if (periodic::in_unit_cell<D>(idx) and onUnitcell) {
                    MWNode<D, T> &fNode = this->fTree->getNode(idx);
                    idx_band.push_back(idx);
                    band->push_back(&fNode);
                }
                if (not onUnitcell) MSG_ABORT("Cannot do with negative operator scale");
            } else
                MSG_ABORT("Cannot manipulate operators with positive operator scale");
        }
        idx[dim]++;
    }
    idx[dim] = l_start;
}

template <int D, typename T> void ConvolutionCalculator<D, T>::calcNode(MWNode<D, T> &node) {
    auto &gNode = static_cast<FunctionNode<D, T> &>(node);
    gNode.zeroCoefs();

    int o_depth = gNode.getScale() - this->oper->getOperatorRoot();
    if (manipulateOperator and this->oper->getOperatorRoot() < 0) o_depth = gNode.getDepth();
    T tmpCoefs[gNode.getNCoefs()];
    OperatorState<D, T> os(gNode, tmpCoefs);
    this->operStat.incrementGNodeCounters(gNode);

    // Get all nodes in f within the bandwith of O in g
    this->band_t[mrcpp_get_thread_num()]->resume();
    std::vector<NodeIndex<D>> idx_band;
    MWNodeVector<D, T> *fBand = makeOperBand(gNode, idx_band);
    this->band_t[mrcpp_get_thread_num()]->stop();

    MWTree<D, T> &gTree = gNode.getMWTree();
    double gThrs = gTree.getSquareNorm();
    if (gThrs > 0.0) {
        auto nTerms = static_cast<double>(this->oper->size());
        auto precFac = this->precFunc(gNode.getNodeIndex());
        gThrs = this->prec * precFac * std::sqrt(gThrs / nTerms);
    }

    os.gThreshold = gThrs;

    this->calc_t[mrcpp_get_thread_num()]->resume();
    bool done = (this->useBandSum and applyBandSum(os, o_depth, *fBand, idx_band));
    if (not done) {
        for (int n = 0; n < fBand->size(); n++) {
            MWNode<D, T> &fNode = *(*fBand)[n];
            NodeIndex<D> &fIdx = idx_band[n];
            os.setFNode(fNode);
            os.setFIndex(fIdx);
            for (int ft = 0; ft < this->nComp; ft++) {
                double fNorm = fNode.getComponentNorm(ft);
                if (fNorm < MachineZero) { continue; }
                os.setFComponent(ft);
                for (int gt = 0; gt < this->nComp; gt++) {
                    if (o_depth == 0 or gt != 0 or ft != 0) {
                        os.setGComponent(gt);
                        applyOperComp(os);
                    }
                }
            }
        }
    }
    this->calc_t[mrcpp_get_thread_num()]->stop();

    this->norm_t[mrcpp_get_thread_num()]->resume();
    gNode.calcNorms();
    this->norm_t[mrcpp_get_thread_num()]->stop();
    delete fBand;
}

/** Apply each component (term) of the operator expansion to a node in f */
template <int D, typename T> void ConvolutionCalculator<D, T>::applyOperComp(OperatorState<D, T> &os) {
    double fNorm = os.fNode->getComponentNorm(os.ft);
    int o_depth = os.fNode->getScale() - this->oper->getOperatorRoot();
    for (int i = 0; i < this->oper->size(); i++) {
        // IMPORTANT: only 0-th dimension
        const OperatorTree &ot = this->oper->getComponent(i, 0);
        const BandWidth &bw = ot.getBandWidth();
        if (os.getMaxDeltaL() > bw.getMaxWidth(o_depth)) { continue; }
        os.fThreshold = getBandSizeFactor(i, o_depth, os) * fNorm;
        applyOperator(i, os);
    }
}

/** @brief Apply a single operator component (term) to a single f-node.
 *
 * @details Apply a single operator component (term) to a single f-node.
 * Whether the operator actualy is applied is determined by a screening threshold.
 * Here we make use of the sparcity of matrices \f$ A, B, C \f$.
 *
 */
template <int D, typename T> void ConvolutionCalculator<D, T>::applyOperator(int i, OperatorState<D, T> &os) {
    MWNode<D, T> &gNode = *os.gNode;
    MWNode<D, T> &fNode = *os.fNode;

    const NodeIndex<D> &fIdx = *os.fIdx;
    const NodeIndex<D> &gIdx = gNode.getNodeIndex();
    int o_depth = gNode.getScale() - this->oper->getOperatorRoot();

    double oNorm = 1.0;
    double **oData = os.getOperData();

    for (int d = 0; d < D; d++) {
        auto &oTree = this->oper->getComponent(i, d);
        int oTransl = fIdx[d] - gIdx[d];

        //  The following will check the actual band width in each direction.
        //  Not needed if the thresholding at the end of this routine is active.
        int a = (os.gt & (1 << d)) >> d;
        int b = (os.ft & (1 << d)) >> d;
        int idx = (a << 1) + b;
        if (oTree.isOutsideBand(oTransl, o_depth, idx)) { return; }

        const OperatorNode &oNode = oTree.getNode(o_depth, oTransl);
        int oIdx = os.getOperIndex(d);
        oNorm *= oNode.getComponentNorm(oIdx);
        oData[d] = const_cast<double *>(oNode.getCoefs()) + oIdx * os.kp1_2;
    }
    double upperBound = oNorm * os.fThreshold;
    if (upperBound > os.gThreshold) {
        this->operStat.incrementFNodeCounters(fNode, os.ft, os.gt);
        tensorApplyOperComp(os);
    }
}

/** Perorm the required linear algebra operations in order to apply an
operator component to a f-node in a n-dimensional tesor space. */
template <int D, typename T> void ConvolutionCalculator<D, T>::tensorApplyOperComp(OperatorState<D, T> &os) {
    T **aux = os.getAuxData();
    double **oData = os.getOperData();
    /*
#ifdef HAVE_BLAS
    double mult = 0.0;
    for (int i = 0; i < D; i++) {
        if (oData[i] != 0) {
            if (i == D - 1) { // Last dir: Add up into g
                mult = 1.0;
            }
            const double *f = aux[i];
            double *g = const_cast<double *>(aux[i + 1]);
            cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, os.kp1_dm1, os.kp1, os.kp1, 1.0, f, os.kp1, oData[i], os.kp1, mult, g, os.kp1_dm1);
        } else {
            // Identity operator in direction i
            Eigen::Map<MatrixXd> f(aux[i], os.kp1, os.kp1_dm1);
            Eigen::Map<MatrixXd> g(aux[i + 1], os.kp1_dm1, os.kp1);
            if (oData[i] == 0) {
                if (i == D - 1) { // Last dir: Add up into g
                    g += f.transpose();
                } else {
                    g = f.transpose();
                }
            }
        }
    }
#else
    */
    for (int i = 0; i < D; i++) {
        Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> f(aux[i], os.kp1, os.kp1_dm1);
        Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> g(aux[i + 1], os.kp1_dm1, os.kp1);
        if (oData[i] != nullptr) {
            Eigen::Map<MatrixXd> op(oData[i], os.kp1, os.kp1);
            if (i == D - 1) { // Last dir: Add up into g
                g.noalias() += f.transpose() * op;
            } else {
                g.noalias() = f.transpose() * op;
            }
        } else {
            // Identity operator in direction i
            if (i == D - 1) { // Last dir: Add up into g
                g.noalias() += f.transpose();
            } else {
                g.noalias() = f.transpose();
            }
        }
    }
    //#endif
}

/** PROTOTYPE: sparse, hierarchical sum factorization over the operator band (D = 3),
 * with operator terms batched in the x-stage.
 *
 * For a term i and a component pair (ft,gt) the contribution to g is
 *   g_gt = sum_{l} Ox_{lx} Oy_{ly} Oz_{lz} f_{l,ft}
 * over the f-nodes l of the band. The nodes are grouped into lines (same ly,lz) and
 * planes (same lz), and the sum is factorized:
 *   x: per line : H1 = sum_{lx in line} f_l^T Ox_{lx}       (K^2 x cK)(cK x K)
 *   y: per plane: H2 = sum_{ly in plane} H1_ly^T Oy_{ly}     (K^2 x cK)(cK x K)
 *   z: once     : g += sum_{lz} H2_lz^T Oz_{lz}              (K^2 x cK)(cK x K)
 * (K = k+1; the operands of each sum are stacked along the inner GEMM dimension.)
 *
 * Term batching: terms are sorted by bandwidth and processed in batches of up to
 * termBatch terms with equal bandwidth. All terms of a batch share the f input of the
 * x-stage, so their operator blocks are placed side by side:
 *   x: per line : [H1_1 ... H1_M] = A^T [Ox_1 ... Ox_M]      (K^2 x cK)(cK x MK)
 * The y- and z-stages are then done per term, as before.
 *
 * Node selection: a node is used by a batch if the standard path would apply it for
 * at least one term of the batch (same per-node screening and bandwidth checks).
 * For terms whose block is outside the band at that translation the block is zero,
 * so the result equals the standard path plus some contributions it screened away.
 * With termBatch = 1 the selection is identical to the standard path.
 *
 * Returns false (caller uses the standard path) if D != 3 or the band is not a full
 * box (manipulateOperator).
 */
template <int D, typename T>
bool ConvolutionCalculator<D, T>::applyBandSum(OperatorState<D, T> &os, int excl_depth, MWNodeVector<D, T> &fBand, std::vector<NodeIndex<D>> &idx_band) {
    if (D != 3) return false;
    using MatT = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
    using StridedMatT = Eigen::Map<MatT, 0, Eigen::OuterStride<>>;
    const int nNodes = fBand.size();
    if (nNodes == 0) return true;

    const int K = os.kp1;
    const int K2 = os.kp1_2;
    const int K3 = os.kp1_d;
    const NodeIndex<D> &gIdx = os.gNode->getNodeIndex();
    const int o_depth = os.gNode->getScale() - this->oper->getOperatorRoot();

    // Band box geometry (makeOperBand: x fastest, then y, then z)
    int sIdx[3], nb[3];
    long tot = 1;
    for (int d = 0; d < 3; d++) {
        sIdx[d] = idx_band[0][d];
        nb[d] = idx_band.back()[d] - sIdx[d] + 1;
        tot *= nb[d];
    }
    if (tot != nNodes) return false;
    const int maxNb = std::max(nb[0], std::max(nb[1], nb[2]));

    // Component norms of all band nodes
    std::vector<double> fN(nNodes * nComp);
    for (int n = 0; n < nNodes; n++)
        for (int ft = 0; ft < nComp; ft++) fN[n * nComp + ft] = fBand[n]->getComponentNorm(ft);

    // Terms sorted by bandwidth
    std::vector<std::pair<int, int>> terms; // (width, term)
    for (int i = 0; i < this->oper->size(); i++) {
        int w = this->oper->getComponent(i, 0).getBandWidth().getMaxWidth(o_depth);
        if (w >= 0) terms.push_back({w, i});
    }
    std::sort(terms.begin(), terms.end());
    const int MB = this->termBatch;

    // Work buffers
    const long tStride = (long)maxNb * K3; // per-term stack of K x K^2 blocks
    std::vector<T> Xbuf(tStride), H1(MB * K3), H2(K3);
    std::vector<T> Ybuf(MB * tStride), Zbuf(MB * tStride);
    std::vector<double> Xop(maxNb * K * MB * K), Yop(MB * maxNb * K2), Zop(MB * maxNb * K2);
    T *gData = os.gNode->getCoefs();

    // Per batch term: operator node pointer and block norms for each direction and local translation
    std::vector<const double *> oPtr(MB * 3 * maxNb);
    std::vector<double> oNrm(MB * 3 * maxNb * 4); // -1: outside band
    auto pIdx = [&](int t, int d, int l) { return (t * 3 + d) * maxNb + l; };
    // Operator block (oIdx k) of batch term t, direction d, local translation l; nullptr if outside band
    auto opBlock = [&](int t, int d, int l, int k) -> const double * {
        int p = pIdx(t, d, l);
        return (oNrm[p * 4 + k] < 0.0) ? nullptr : oPtr[p] + k * K2;
    };

    // Selected nodes, grouped: planes -> lines -> nodes
    struct Line {
        int ly;
        std::vector<int> lx;
    };
    struct Plane {
        int lz;
        std::vector<Line> lines;
    };
    std::vector<Plane> planes;

    // r(K^2 x ncol) (+)= A(rows x K^2)^T * O(rows x ncol)
    auto gemm = [&](const T *A, const double *O, int rows, int ncol, T *out, bool add) {
        Eigen::Map<const MatT> a(A, rows, K2);
        Eigen::Map<const MatrixXd> o(O, rows, ncol);
        Eigen::Map<MatT> r(out, K2, ncol);
        if (add) {
            r.noalias() += a.transpose() * o;
        } else {
            r.noalias() = a.transpose() * o;
        }
    };
    // Copy a K x K^2 block into row block j of a stack with c blocks
    auto stackData = [&](T *buf, int c, int j, const T *src) {
        StridedMatT dst(buf + j * K, K, K2, Eigen::OuterStride<>(c * K));
        dst = Eigen::Map<const MatT>(src, K, K2);
    };
    // Copy a K x K operator block (or zeros) into block (j, t) of a (c K) x (nt K) matrix
    auto stackOp = [&](double *buf, int c, int nt, int j, int t, const double *src) {
        Eigen::Map<MatrixXd> dst(buf, c * K, nt * K);
        if (src == nullptr) {
            dst.block(j * K, t * K, K, K).setZero();
        } else {
            dst.block(j * K, t * K, K, K) = Eigen::Map<const MatrixXd>(src, K, K);
        }
    };

    size_t b0 = 0;
    while (b0 < terms.size()) {
        // Next batch: up to MB terms with the same bandwidth
        const int w = terms[b0].first;
        size_t b1 = b0;
        while (b1 < terms.size() and terms[b1].first == w and (int)(b1 - b0) < MB) b1++;
        const int nt = b1 - b0;

        int lo[3], hi[3];
        bool empty = false;
        for (int d = 0; d < 3; d++) {
            lo[d] = std::max(0, gIdx[d] - w - sIdx[d]);
            hi[d] = std::min(nb[d] - 1, gIdx[d] + w - sIdx[d]);
            if (hi[d] < lo[d]) empty = true;
        }
        if (empty) {
            b0 = b1;
            continue;
        }

        for (int t = 0; t < nt; t++) {
            const int i = terms[b0 + t].second;
            for (int d = 0; d < 3; d++) {
                OperatorTree &oTree = this->oper->getComponent(i, d);
                for (int l = lo[d]; l <= hi[d]; l++) {
                    const int p = pIdx(t, d, l);
                    const int oTransl = sIdx[d] + l - gIdx[d];
                    bool in[4], any = false;
                    for (int k = 0; k < 4; k++) {
                        in[k] = not oTree.isOutsideBand(oTransl, o_depth, k);
                        oNrm[p * 4 + k] = -1.0;
                        any = any or in[k];
                    }
                    oPtr[p] = nullptr;
                    if (not any) continue;
                    const OperatorNode &oNode = oTree.getNode(o_depth, oTransl);
                    oPtr[p] = oNode.getCoefs();
                    for (int k = 0; k < 4; k++)
                        if (in[k]) oNrm[p * 4 + k] = oNode.getComponentNorm(k);
                }
            }
        }

        for (int ft = 0; ft < nComp; ft++) {
            for (int gt = 0; gt < nComp; gt++) {
                if (excl_depth != 0 and gt == 0 and ft == 0) continue;
                const int ox = GET_OP_IDX(ft, gt, 0);
                const int oy = GET_OP_IDX(ft, gt, 1);
                const int oz = GET_OP_IDX(ft, gt, 2);

                // Select nodes: used if the standard path applies it for any term of the batch
                planes.clear();
                for (int lz = lo[2]; lz <= hi[2]; lz++) {
                    bool newPlane = true;
                    for (int ly = lo[1]; ly <= hi[1]; ly++) {
                        bool newLine = true;
                        for (int lx = lo[0]; lx <= hi[0]; lx++) {
                            const int n = lx + nb[0] * (ly + nb[1] * lz);
                            const double fNorm = fN[n * nComp + ft];
                            if (fNorm < MachineZero) continue;
                            bool use = false;
                            for (int t = 0; t < nt; t++) {
                                const double nx = oNrm[pIdx(t, 0, lx) * 4 + ox];
                                const double ny = oNrm[pIdx(t, 1, ly) * 4 + oy];
                                const double nz = oNrm[pIdx(t, 2, lz) * 4 + oz];
                                if (nx < 0.0 or ny < 0.0 or nz < 0.0) continue;
                                const double bsf = (*this->bandSizes[terms[b0 + t].second])(o_depth, gt * nComp + ft);
                                if (fNorm * bsf * nx * ny * nz > os.gThreshold) {
                                    this->operStat.incrementFNodeCounters(*fBand[n], ft, gt);
                                    use = true;
                                }
                            }
                            if (not use) continue;
                            if (newPlane) {
                                planes.push_back({lz, {}});
                                newPlane = false;
                            }
                            if (newLine) {
                                planes.back().lines.push_back({ly, {}});
                                newLine = false;
                            }
                            planes.back().lines.back().lx.push_back(lx);
                        }
                    }
                }
                if (planes.empty()) continue;

                const int cz = planes.size();
                std::vector<char> zAny(nt, 0);
                for (int p = 0; p < cz; p++) {
                    const Plane &pl = planes[p];
                    const int cy = pl.lines.size();
                    std::vector<char> yAny(nt, 0);
                    for (int j = 0; j < cy; j++) {
                        const Line &ln = pl.lines[j];
                        const int cx = ln.lx.size();
                        // x stage, all batch terms in one GEMM: H1 (K^2 x nt K)
                        const T *A;
                        if (cx == 1) {
                            A = fBand[ln.lx[0] + nb[0] * (ln.ly + nb[1] * pl.lz)]->getCoefs() + ft * K3;
                        } else {
                            for (int q = 0; q < cx; q++) {
                                const int n = ln.lx[q] + nb[0] * (ln.ly + nb[1] * pl.lz);
                                stackData(Xbuf.data(), cx, q, fBand[n]->getCoefs() + ft * K3);
                            }
                            A = Xbuf.data();
                        }
                        for (int q = 0; q < cx; q++)
                            for (int t = 0; t < nt; t++) stackOp(Xop.data(), cx, nt, q, t, opBlock(t, 0, ln.lx[q], ox));
                        gemm(A, Xop.data(), cx * K, nt * K, H1.data(), false);

                        // Hand the per-term results to the y stage
                        for (int t = 0; t < nt; t++) {
                            const double *oyb = opBlock(t, 1, ln.ly, oy);
                            stackData(Ybuf.data() + t * tStride, cy, j, H1.data() + t * K3);
                            stackOp(Yop.data() + t * maxNb * K2, cy, 1, j, 0, oyb);
                            if (oyb != nullptr) yAny[t] = 1;
                        }
                    }
                    // y stage, per term
                    for (int t = 0; t < nt; t++) {
                        const double *ozb = (yAny[t]) ? opBlock(t, 2, pl.lz, oz) : nullptr;
                        if (ozb != nullptr) {
                            gemm(Ybuf.data() + t * tStride, Yop.data() + t * maxNb * K2, cy * K, K, H2.data(), false);
                            stackData(Zbuf.data() + t * tStride, cz, p, H2.data());
                            zAny[t] = 1;
                        } else {
                            StridedMatT(Zbuf.data() + t * tStride + p * K, K, K2, Eigen::OuterStride<>(cz * K)).setZero();
                        }
                        stackOp(Zop.data() + t * maxNb * K2, cz, 1, p, 0, ozb);
                    }
                }
                // z stage, per term, accumulated into g
                T *gOut = gData + gt * K3;
                for (int t = 0; t < nt; t++) {
                    if (zAny[t]) gemm(Zbuf.data() + t * tStride, Zop.data() + t * maxNb * K2, cz * K, K, gOut, true);
                }
            }
        }
        b0 = b1;
    }
    return true;
}

template <int D, typename T> void ConvolutionCalculator<D, T>::touchParentNodes(MWTree<D, T> &tree) const {
    if (not manipulateOperator) {
        const auto oper_scale = this->oper->getOperatorRoot();
        auto car_prod = math_utils::cartesian_product(std::vector<int>{-1, 0}, D);
        for (auto i = -1; i > oper_scale - 1; i--) {
            for (auto &a : car_prod) {
                std::array<int, D> l{};
                std::copy_n(a.begin(), D, l.begin());
                NodeIndex<D> idx(i, l);
                tree.getNode(idx);
                this->fTree->getNode(idx);
            }
        }
    }
}

template <int D, typename T> MWNodeVector<D, T> *ConvolutionCalculator<D, T>::getInitialWorkVector(MWTree<D, T> &tree) const {
    auto *nodeVec = new MWNodeVector<D, T>;
    if (tree.isPeriodic()) touchParentNodes(tree);
    tree_utils::make_node_table(tree, *nodeVec);
    return nodeVec;
}

template class ConvolutionCalculator<1, double>;
template class ConvolutionCalculator<2, double>;
template class ConvolutionCalculator<3, double>;

template class ConvolutionCalculator<1, ComplexDouble>;
template class ConvolutionCalculator<2, ComplexDouble>;
template class ConvolutionCalculator<3, ComplexDouble>;

} // namespace mrcpp
