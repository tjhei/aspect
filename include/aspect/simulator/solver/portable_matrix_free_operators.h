// ------------------------------------------------------
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// SPDX-FileCopyrightText: Copyright (C) 2026 by the ASPECT authors.
//
// This file is part of ASPECT.
//
// Detailed license information governing the source code and
// contributions can be found in the folder LICENSES and in
// LICENSE and CONTRIBUTING.md at the top level directory.
//
// ------------------------------------------------------

#ifndef _aspect_simulator_solver_portable_matrix_free_operators_h
#define _aspect_simulator_solver_portable_matrix_free_operators_h

#include <aspect/global.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/matrix_free/portable_fe_evaluation.h>
#include <deal.II/matrix_free/tools.h>
#include <deal.II/multigrid/mg_transfer_matrix_free.h>
#include <deal.II/multigrid/portable_mg_transfer_global_coarsening.h>

namespace aspect
{
  namespace PortableStokesOperators
  {
    using VectorType = dealii::LinearAlgebra::distributed::Vector<double, MemorySpace::Default>;
    using BlockVectorType = dealii::LinearAlgebra::distributed::BlockVector<double, MemorySpace::Default>;

    // One DGQ0 viscosity per locally owned cell, in Portable::MatrixFree order.
    struct Coefficients
    {
      Kokkos::View<double *, MemorySpace::Default::kokkos_space> viscosity;
      double pressure_scaling = 1.;

      template <int dim>
      void reinit(const Portable::MatrixFree<dim,double> &data,
                  const DoFHandler<dim> &projection,
                  const dealii::LinearAlgebra::distributed::Vector<double> &values,
                  const double scaling)
      {
        AssertDimension(projection.get_fe().n_dofs_per_cell(), 1);
        pressure_scaling = scaling;
        const auto n_cells = values.locally_owned_size();
        if (viscosity.extent(0) != n_cells)
          viscosity = decltype(viscosity)("Stokes viscosity", n_cells);

        auto host = Kokkos::create_mirror_view(viscosity);
        unsigned int i = 0;
        std::vector<types::global_dof_index> indices(1);
        for (const auto &color : data.get_colored_graph())
          for (const auto &cell : color)
            {
              cell->as_dof_handler_iterator(projection)->get_dof_indices(indices);
              host(i++) = values[indices[0]];
            }
        AssertDimension(i, n_cells);
        Kokkos::deep_copy(viscosity, host);
      }

      template <typename Evaluation>
      DEAL_II_HOST_DEVICE double get_viscosity(Evaluation &fe) const
      {
        // The cell index is relative to the current color. Convert the
        // padded row offset to a cell offset as in Data::local_q_point_id().
        const auto &data = fe.get_matrix_free_data()->precomputed_data[0];
        return viscosity(data.row_start / data.padding_length + fe.get_current_cell_index());
      }

      std::size_t memory_consumption() const
      {
        return sizeof(*this) + viscosity.extent(0) * sizeof(double);
      }
    };

    // The A block and the scaled pressure mass matrix share the same
    // interface for Chebyshev smoothing, including diagonal assembly.
    template <int dim, int degree, bool velocity>
    class DiagonalBlock : public EnableObserverPointer
    {
        using MatrixFreeType = Portable::MatrixFree<dim, double>;
        static constexpr unsigned int index = velocity ? 0 : 1;
        static constexpr int fe_degree = velocity ? degree : degree-1;
        static constexpr int components = velocity ? dim : 1;
        static constexpr auto flags = velocity ? EvaluationFlags::gradients : EvaluationFlags::values;
        using Evaluation = Portable::FEEvaluation<dim, fe_degree, degree+1, components, double>;

      public:
        struct Kernel
        {
          static constexpr unsigned int n_q_points = dealii::Utilities::pow(degree+1,dim);
          Coefficients coefficients;

          // Use the same quadrature operation for vmult and diagonal assembly.
          DEAL_II_HOST_DEVICE void operator()(Evaluation *fe, const int q) const
          {
            if constexpr (velocity)
              fe->submit_symmetric_gradient(2.0 * coefficients.get_viscosity(*fe) * fe->get_symmetric_gradient(q), q);
            else
              fe->submit_value(coefficients.pressure_scaling * coefficients.pressure_scaling
                               / coefficients.get_viscosity(*fe) * fe->get_value(q), q);
          }

          DEAL_II_HOST_DEVICE void operator()(const typename MatrixFreeType::Data *data,
                                              const Portable::DeviceVector<double> &src,
                                              Portable::DeviceVector<double> &dst) const
          {
            Evaluation fe(data, index);
            fe.read_dof_values(src);
            fe.evaluate(flags);
            data->for_each_quad_point([&](const int q)
            {
              (*this)(&fe,q);
            });
            fe.integrate(flags);
            fe.distribute_local_to_global(dst);
          }
        };

      private:
        std::shared_ptr<MatrixFreeType> data;
        const Coefficients *coefficients = nullptr;
        std::shared_ptr<DiagonalMatrix<VectorType>> inverse_diagonal;

      public:
        void initialize(const std::shared_ptr<MatrixFreeType> &matrix_free, const Coefficients &values)
        {
          data = matrix_free;
          coefficients = &values;
        }

        void initialize_dof_vector(VectorType &v) const
        {
          data->initialize_dof_vector(v,index);
        }

        types::global_dof_index m() const
        {
          return data->get_vector_partitioner(index)->size();
        }

        void vmult(VectorType &dst, const VectorType &src) const
        {
          dst = 0.;
          data->cell_loop(Kernel {*coefficients},src,dst);
          data->copy_constrained_values(src,dst,index);
        }

        void Tvmult(VectorType &dst, const VectorType &src) const
        {
          vmult(dst,src);
        }

        void compute_diagonal()
        {
          inverse_diagonal = std::make_shared<DiagonalMatrix<VectorType>>();
          auto &diagonal = inverse_diagonal->get_vector();
          initialize_dof_vector(diagonal);
          MatrixFreeTools::compute_diagonal<dim,fe_degree,degree+1,components,double>(
            *data, diagonal, Kernel {*coefficients}, flags, flags, index);
          double *entries = diagonal.get_values();
          Kokkos::parallel_for("Invert Stokes block diagonal", diagonal.locally_owned_size(),
                               KOKKOS_LAMBDA(const int i)
          {
            Assert(entries[i] > 0., ExcInternalError());
            entries[i] = 1. / entries[i];
          });
        }

        // Chebyshev compiles a fallback that reads individual entries on
        // the host. We always supply the assembled inverse diagonal.
        double el(const types::global_dof_index, const types::global_dof_index) const
        {
          AssertThrow(false, ExcNotImplemented());
        }

        std::shared_ptr<DiagonalMatrix<VectorType>> get_matrix_diagonal_inverse() const
        {
          return inverse_diagonal;
        }
    };


    // The Schur preconditioner needs only the pressure-to-velocity term
    // of the coupled Stokes operator.
    template <int dim, int degree, bool bt_only>
    class BlockOperator
    {
        using MatrixFreeType = Portable::MatrixFree<dim, double>;

      public:
        struct Kernel
        {
          static constexpr unsigned int n_q_points = dealii::Utilities::pow(degree+1,dim);
          Coefficients coefficients;

          DEAL_II_HOST_DEVICE void operator()(const typename MatrixFreeType::Data *data,
                                              const Portable::DeviceBlockVector<double> &src,
                                              Portable::DeviceBlockVector<double> &dst) const
          {
            Portable::FEEvaluation<dim,degree,degree+1,dim,double> u(data,0);
            Portable::FEEvaluation<dim,degree-1,degree+1,1,double> p(data,1);
            if constexpr (!bt_only)
              {
                u.read_dof_values(src.block(0));
                u.evaluate(EvaluationFlags::gradients);
              }
            p.read_dof_values(src.block(1));
            p.evaluate(EvaluationFlags::values);
            data->for_each_quad_point([&](const int q)
            {
              const double pressure = coefficients.pressure_scaling * p.get_value(q);
              if constexpr (bt_only)
                u.submit_divergence(-pressure,q);
              else
                {
                  const auto strain_rate = u.get_symmetric_gradient(q);
                  auto stress = 2.0 * coefficients.get_viscosity(u) * strain_rate;
                  for (unsigned int d=0; d<dim; ++d)
                    stress[d][d] -= pressure;
                  u.submit_symmetric_gradient(stress,q);
                  p.submit_value(-coefficients.pressure_scaling * trace(strain_rate),q);
                }
            });
            u.integrate(EvaluationFlags::gradients);
            u.distribute_local_to_global(dst.block(0));
            if constexpr (!bt_only)
              {
                p.integrate(EvaluationFlags::values);
                p.distribute_local_to_global(dst.block(1));
              }
          }
        };

      private:
        std::shared_ptr<MatrixFreeType> data;
        const Coefficients *coefficients = nullptr;

      public:
        void initialize(const std::shared_ptr<MatrixFreeType> &matrix_free, const Coefficients &values)
        {
          data = matrix_free;
          coefficients = &values;
        }

        void initialize_dof_vector(BlockVectorType &v) const
        {
          data->initialize_dof_vector(v);
        }

        void vmult(BlockVectorType &dst, const BlockVectorType &src) const
        {
          dst = 0.;
          data->cell_loop(Kernel {*coefficients},src,dst);
          if constexpr (bt_only)
            data->set_constrained_values(0.,dst.block(0),0);
          else
            data->copy_constrained_values(src,dst);
        }
    };


    template <int dim, int degree>
    struct PortableBackend
    {
      using MemorySpace = dealii::MemorySpace::Default;
      using MatrixFreeType = Portable::MatrixFree<dim,double>;
      using CellData = Coefficients;
      using StokesMatrixType = BlockOperator<dim,degree,false>;
      using BTBlockOperatorType = BlockOperator<dim,degree,true>;
      using ABlockMatrixType = DiagonalBlock<dim,degree,true>;
      using SchurComplementMatrixType = DiagonalBlock<dim,degree,false>;
      using GMGABlockMatrixType = ABlockMatrixType;
      using GMGSchurComplementMatrixType = SchurComplementMatrixType;
      using TransferType = MGTransferMatrixFree<dim,double,MemorySpace>;
      using TwoLevelTransferType = Portable::MGTwoLevelTransfer<dim,VectorType>;
    };
  }
}

#endif
