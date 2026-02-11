/*! \file	IterMethod.cu
 *
 * \brief	Iteration methods for the calculation of stable interface structure;
 */

#include "Data.h"
#include "Head.h"
#include "DataOperators.h"
#include "Mytimer.h"
#include "Functs.h"

/**
 * \brief	Choose iteration method;
 */
void fn_choose_method		(	stu_system_param		*ssysparam )
{
    printf(" <========== Iteration for the calculation of ");
	printf("stable interface structure ==========> \n\n");
	checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

	/* save GB init Value: rhoJCplx, rhoCplx, density, sys_projPlane */
	fn_disp_system_density ( ssysparam, 0 );

	tvec<double> energy = fn_tvec_init_g <double> ( 3 );
	fn_Dtvec_setValue ( energy, 0.0 );
	int iterator = 0;

	/* parameters; */
	int		nd	   	= ssysparam->sGJPv->nd;
	int		xlen  	= ssysparam->sGJPv->xlen;
	int cplxReDofs 	= ssysparam->cplxReDofs;	
	int iter_load	= ssysparam->iter_load;
	int	rhsLen	   	= nd * cplxReDofs;
	
	/* choose iteration method; */
	printf("\t Iteration method is %s.\n", ssysparam->iter_method);
	if ( strcmp(ssysparam->iter_method, "SIS") == 0 )
		iterator = fn_sis_method ( ssysparam, energy );
	else if ( strcmp(ssysparam->iter_method, "APG") == 0 )
		iterator = fn_apg_method ( ssysparam, energy, ssysparam->tol );
	else if ( strcmp(ssysparam->iter_method, "APG_BDF2") == 0 )
	{
		printf("\n===> APG step: \n");
		iterator = fn_apg_method ( ssysparam, energy, ssysparam->bdf_tol );
		printf("\n===> BDF step: \n");
		iterator = fn_bdf_method ( ssysparam, energy, iterator );
	}
	else
	{
		printf("Error use 'fn_choose_method'\n");
		printf("Iteration method %s is out of consideration.\n", ssysparam->iter_method);
		return;
	}

	checkCudaErrors( cudaDeviceSynchronize() );
    timer.pause();
	printf("\n\t ***** time cost of iteration: %f seconds *****\n\n", timer.get_current_time());
	
	/* save stable GB: rhoJCplx, rhoCplx, density */
	fn_disp_system_density ( ssysparam, -1 );

	fn_tvec_free_g <double>				( energy );
}



/**
 * \brief	Semi-implicit method;
 */
int fn_bdf_method 	(	stu_system_param		*ssysparam,
						tvec<double>			energy,
						int 					iterator )
{
	double  tol 		= ssysparam->tol;
	double	tolham		= ssysparam->tolham;
	int		bbType	    = 1;						// the type of BB stepping size;
	double	step_size	= ssysparam->bdf_step_size;	// initial step size;
	int		iter_max	= ssysparam->iter_max;
	int		print_step	= ssysparam->print_step;
	int		save_step	= ssysparam->save_step;

	double	model_xi	= ssysparam->model_xi;
	double	model_tau   = ssysparam->model_tau;
	double	model_gamma = ssysparam->model_gamma;
	double	model_kappa = ssysparam->model_kappa;
	cufftDoubleComplex *mass;
	double massAbs;
    cudaMalloc((void **)&mass, 1 * sizeof(cufftDoubleComplex));

	/* memory allocation; */
	int		nd	   = ssysparam->sGJPv->nd;
	int		xlen   = ssysparam->sGJPv->xlen;
	int cplxReDofs = ssysparam->cplxReDofs;	
	int Four_num   = ssysparam->Four_num;
	int	rhsLen	   = nd * cplxReDofs;
	int bndLen 	   = xlen * cplxReDofs;

	tvec<cufftDoubleComplex> rhoJCplxNew	 = fn_tvec_init_g<cufftDoubleComplex> ( rhsLen );
	tvec<cufftDoubleComplex> iter_rhs		 = fn_tvec_init_g<cufftDoubleComplex> ( rhsLen );

	size_t bufferSize = 0;
    void *Buffer = NULL;
	cusparseConstSpMatDescr_t matA;
	cusparseCreateConstCsr( &matA, rhsLen, rhsLen,
							ssysparam->interact_grad.nnz,
                            ssysparam->interact_grad.IA,
                            ssysparam->interact_grad.JA,
							ssysparam->interact_grad.val,
                            CUSPARSE_INDEX_32I,
                            CUSPARSE_INDEX_32I,
                            CUSPARSE_INDEX_BASE_ZERO,
                            CUDA_R_64F);
	cusparseDnVecDescr_t VecX;
	cusparseDnVecDescr_t VecY;
	cusparseCreateDnVec( 	&VecX,
							rhsLen,
							rhoJCplxNew.val,
							CUDA_C_64F );

	cusparseCreateDnVec( 	&VecY,
							rhsLen,
							ssysparam->grad_err.val,
							CUDA_C_64F );
	cuDoubleComplex alpha2 = {1.0, 0.0};
	cuDoubleComplex beta2  = {0.0, 0.0};
	cusparseSpMV_bufferSize( 	ssysparam->cuSparseHandle,
								CUSPARSE_OPERATION_NON_TRANSPOSE,
								&alpha2,
								matA,  // non-const descriptor supported
								VecX,  // non-const descriptor supported
								&beta2,
								VecY,
								CUDA_C_64F,
								CUSPARSE_SPMV_ALG_DEFAULT,
								&bufferSize);
	cudaMalloc(&Buffer, bufferSize);
	cusparseSpMV_preprocess(	ssysparam->cuSparseHandle,
								CUSPARSE_OPERATION_NON_TRANSPOSE,
								&alpha2,
								matA,  // non-const descriptor supported
								VecX,  // non-const descriptor supported
								&beta2,
								VecY,
								CUDA_C_64F,
								CUSPARSE_SPMV_ALG_DEFAULT,
                            	Buffer);

	/* iter_matrix = alpha * G0innd0JJ + beta * interact_grad */
	int blockSize = 256;
    int numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
	kernel_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
													ssysparam->sGJPv->innSMatd0JJ.JA,	
													ssysparam->sGJPv->innSMatd0JJ.val,
													ssysparam->iter_matrix.IA,
													ssysparam->iter_matrix.JA,
													ssysparam->iter_matrix.val,
													nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
													cplxReDofs);
	

	double alpha1 = 1.0/(2.0/3.0*step_size);
	double beta1  = model_xi;

	numBlocks = (rhsLen + blockSize - 1) / blockSize;
	kernel_CSRmat_add <<<numBlocks, blockSize>>> (	ssysparam->interact_grad.IA, 
													ssysparam->interact_grad.JA, 
													ssysparam->interact_grad.val, 
													ssysparam->iter_matrix.IA,
													ssysparam->iter_matrix.JA,
													ssysparam->iter_matrix.val,
													beta1, alpha1, rhsLen);

	tvec<cufftDoubleComplex> iter_matrix_Z = fn_tvec_init_g <cufftDoubleComplex> ( ssysparam->iter_matrix.nnz );
	numBlocks = (ssysparam->iter_matrix.nnz + blockSize - 1) / blockSize;
	kernel_tvec_D2Z <<<numBlocks,  blockSize>>>( ssysparam->iter_matrix.val, iter_matrix_Z.val, ssysparam->iter_matrix.nnz);

	cusparseMatDescr_t descrD;
	cusparseCreateMatDescr(&descrD);
	cusparseSetMatType(descrD, CUSPARSE_MATRIX_TYPE_GENERAL);
	cusparseSetMatIndexBase(descrD, CUSPARSE_INDEX_BASE_ZERO);
	int singularity;

	/* initialization; */
	double res = 1.0;
	double hamilton, hamiltonOld, diffham;

	int isDecay = 1;
	hamiltonOld = 100.0;
	diffham		= 1.0;
	double epsd = 1.0e-16;

    tvec<double> energy_h = fn_tvec_init_c<double> (3);


	while ( iterator < iter_max )
	{
		/* calculate free energy and entropy gradient; */
		fn_calc_system_energy ( ssysparam, ssysparam->scbndv->rhoJCplx, energy, true );
		checkCudaErrors( cudaMemcpy(energy_h.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );

		if ( iterator%print_step == 0 )
		{
			massAbs = fn_obt_mass ( ssysparam, ssysparam->scbndv->rhoJCplx, mass );
			printf("\nIterator %d: step_size = %.6e \t res = %.10e", iterator, step_size, res);
			printf(" \t diffham = %.10e \t isDecay = %d\n", diffham, isDecay);
			printf("\t Laplace term: % .10e \t Nonlinear term: % .10e ", 
					energy_h.val[0], energy_h.val[1]);
			printf("\t hamilton = % .10e\n", energy_h.val[2]);
			printf("\t Mass: %.10e\n", massAbs);
		}
		hamilton = energy_h.val[2];
		diffham = hamilton - hamiltonOld;
		hamiltonOld = hamilton;

		/* set flag to check if the hamilton energy is decay; */
		if ( diffham < 0 )
			isDecay = 1;
		else
			isDecay = 0;

		fn_obt_iter_rhs_bdf ( ssysparam );


		/* 1.0/stepSize * iter_rho_rhs - iter_entropy_rhs */
		checkCudaErrors( cudaMemcpy(	iter_rhs.val, ssysparam->iter_rho_rhs.val, sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
		checkCudaErrors( cublasZdscal(	ssysparam->cuBlasHandle, rhsLen, &alpha1, iter_rhs.val, 1));
		alpha2.x = -1.0;
		checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, rhsLen, &alpha2, ssysparam->iter_entropy_rhs.val, 1, iter_rhs.val, 1) );
		
		fn_cusolverSpZcsrlsvcholsvBatched ( iter_matrix_Z, ssysparam->iter_matrix, iter_rhs, rhoJCplxNew,
												descrD, ssysparam->cuSolverHandle, nd, cplxReDofs, ssysparam->sGJPv->innSMatd0JJ.nnz );

		// checkCudaErrors( cusolverSpZcsrlsvchol( ssysparam->cuSolverHandle, 
		// 									rhsLen, ssysparam->iter_matrix.nnz, 
		// 									descrD, 
		// 									iter_matrix_Z.val, ssysparam->iter_matrix.IA, ssysparam->iter_matrix.JA, 
		// 									iter_rhs.val,
		// 									1e-6,  
		// 									0,
		// 									rhoJCplxNew.val, 
		// 									&singularity) );


		/* rhoJCplxNew first nd, mass conservation */
		checkCudaErrors( cudaMemcpy(rhoJCplxNew.val, ssysparam->massVec.val, sizeof(cufftDoubleComplex)*nd, cudaMemcpyDeviceToDevice) );

		/* interact_grad * rhoJCplxNew,  sparseMat * denseVec */
		alpha2.x = 1.0;
		cusparseSpMV(   ssysparam->cuSparseHandle,
						CUSPARSE_OPERATION_NON_TRANSPOSE,
						&alpha2,
						matA,  
						VecX,  
						&beta2,
						VecY,
						CUDA_C_64F,
						CUSPARSE_SPMV_ALG_DEFAULT,
						Buffer);

		checkCudaErrors( cublasZdscal(	ssysparam->cuBlasHandle, rhsLen, &model_xi, ssysparam->grad_err.val, 1) );
	
		checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, rhsLen, &alpha2, ssysparam->iter_entropy_rhs.val, 1, ssysparam->grad_err.val, 1) );
		
		checkCudaErrors( cudaMemset(ssysparam->grad_err.val, 0, nd * sizeof(cufftDoubleComplex)) );

		res = fn_Ztvec_maxAbs ( ssysparam->grad_err );

		/* transpose rhoJCplxNew */
		checkCudaErrors( cudaMemcpy( 	ssysparam->scbndv->rhoJCplxOld.val, ssysparam->scbndv->rhoJCplx.val, sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
		checkCudaErrors( cublasZgeam(	ssysparam->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, cplxReDofs, nd,
										&alpha2, rhoJCplxNew.val, nd,
										&beta2, rhoJCplxNew.val, cplxReDofs, ssysparam->scbndv->rhoJCplx.val, cplxReDofs) );
		if ( (iterator % save_step) == 0 && iterator > 0 )
			fn_disp_system_density (ssysparam, iterator);
			
		iterator ++;
        if ( res < tol || fabs(diffham) < tolham )
			break;
	}

	/* output data about the stationary state; */
	fn_calc_system_energy ( ssysparam, ssysparam->scbndv->rhoJCplx, energy, false );
	checkCudaErrors( cudaMemcpy(energy_h.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
	hamilton = energy_h.val[2];
	printf("\n\t ***** the interface system\n");
	printf("\t ***** iterator = %d \t step size = %.6e\n", iterator, step_size);
	printf("\t ***** res = % .10e \t diffham = % .10e\n", res, diffham);
	printf("\t ***** Laplace term: % .15e,\t Nonlinear term: % .15e\n", 
			energy_h.val[0], energy_h.val[1]);
	printf("\t ***** hamilton = % .20e\n\n", energy_h.val[2]);

	checkCudaErrors( cudaFree(mass) );
	fn_tvec_free_g <cufftDoubleComplex> (ssysparam->scbndv->rhoJCplxOld);
	fn_tvec_free_g <cufftDoubleComplex> (rhoJCplxNew);
	fn_tvec_free_g <cufftDoubleComplex> (iter_rhs);
	fn_tvec_free_g <cufftDoubleComplex> (iter_matrix_Z);
	
	fn_tvec_free_c <double>	(energy_h); 	
	
	checkCudaErrors( cusparseDestroyMatDescr(descrD) );
	checkCudaErrors( cusparseDestroySpMat(matA) );
	checkCudaErrors( cusparseDestroyDnVec(VecX) );
	checkCudaErrors( cusparseDestroyDnVec(VecY) );
	
	checkCudaErrors( cudaFree(Buffer) );
	return iterator;
}





/**
 * \brief	Semi-implicit method;
 */
int fn_sis_method 	(	stu_system_param		*ssysparam,
						tvec<double>			energy )
{
	double  tol			= ssysparam->tol;
	double	tolham		= ssysparam->tolham;
	double	step_size	= ssysparam->step_size;
	int		iter_max	= ssysparam->iter_max;
	int		print_step	= ssysparam->print_step;
	int		save_step	= ssysparam->save_step;

	double	model_xi	= ssysparam->model_xi;
	double	model_tau   = ssysparam->model_tau;
	double	model_gamma = ssysparam->model_gamma;
	double	model_kappa = ssysparam->model_kappa;
	cufftDoubleComplex *mass;
	double massAbs;
    cudaMalloc((void **)&mass, 1 * sizeof(cufftDoubleComplex));
	
	/* memory allocation; */
	int		nd	   = ssysparam->sGJPv->nd;
	int		xlen   = ssysparam->scbndv->xlen;
	int		Four_num = ssysparam->Four_num;
	int cplxReDofs = ssysparam->cplxReDofs;	
	int	rhsLen	   = nd * cplxReDofs;
	tvec<cufftDoubleComplex> rhoJCplxNew	 = fn_tvec_init_g<cufftDoubleComplex> ( rhsLen );
	tvec<cufftDoubleComplex> iter_rhs		 = fn_tvec_init_g<cufftDoubleComplex> ( rhsLen );


	double alpha1 = 1.0/step_size;
	double beta1  = model_xi;

	/* iter_matrix = beta * interact_grad + alpha * G0innd0JJ */
	ssysparam->iter_matrix 	  = fn_tCSRmat_init_g<double> (rhsLen, rhsLen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz);
	int blockSize = 256;
    int numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
	kernel_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
													ssysparam->sGJPv->innSMatd0JJ.JA,	
													ssysparam->sGJPv->innSMatd0JJ.val,
													ssysparam->iter_matrix.IA,
													ssysparam->iter_matrix.JA,
													ssysparam->iter_matrix.val,
													nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
													cplxReDofs);

	/* iter_matrix = beta1 * interact_grad + alpha1 * iter_matrix */
	numBlocks = (rhsLen + blockSize - 1) / blockSize;
	kernel_CSRmat_add <<<numBlocks, blockSize>>> (	ssysparam->interact_grad.IA, 
													ssysparam->interact_grad.JA, 
													ssysparam->interact_grad.val, 
													ssysparam->iter_matrix.IA,
													ssysparam->iter_matrix.JA,
													ssysparam->iter_matrix.val,
													beta1, alpha1, rhsLen);

	tvec<cufftDoubleComplex> iter_matrix_Z  = fn_tvec_init_g <cufftDoubleComplex> ( ssysparam->iter_matrix.nnz );
	numBlocks = (ssysparam->iter_matrix.nnz + blockSize - 1) / blockSize;
	kernel_tvec_D2Z <<<numBlocks,  blockSize>>>( ssysparam->iter_matrix.val , iter_matrix_Z.val, ssysparam->iter_matrix.nnz);


	cusparseConstSpMatDescr_t matA;
	cusparseCreateConstCsr( &matA, rhsLen, rhsLen,
							ssysparam->interact_grad.nnz,
                            ssysparam->interact_grad.IA,
                            ssysparam->interact_grad.JA,
							ssysparam->interact_grad.val,
                            CUSPARSE_INDEX_32I,
                            CUSPARSE_INDEX_32I,
                            CUSPARSE_INDEX_BASE_ZERO,
                            CUDA_R_64F);
	cusparseConstDnVecDescr_t VecX;
	cusparseDnVecDescr_t VecY;
	size_t bufferSize = 0;
    void *Buffer = NULL;
	
			
	/* initialization; */
	int iter_load = ssysparam->iter_load;
	int iterator = iter_load;
	double res = 1.0;
	double hamilton, hamiltonOld, diffham;

	int isDecay = 1;
	hamiltonOld = 100.0;
	diffham		= 1.0;
	double epsd = 1.0e-16;

	cusparseCreateConstDnVec( 	&VecX,
								rhsLen,
								rhoJCplxNew.val,
								CUDA_C_64F );

	cusparseCreateDnVec( 		&VecY,
								rhsLen,
								ssysparam->grad_err.val,
								CUDA_C_64F );
	cuDoubleComplex alpha2 = {1.0, 0.0};
	cuDoubleComplex beta2  = {0.0, 0.0};
	cusparseSpMV_bufferSize( 	ssysparam->cuSparseHandle,
								CUSPARSE_OPERATION_NON_TRANSPOSE,
								&alpha2,
								matA,  // non-const descriptor supported
								VecX,  // non-const descriptor supported
								&beta2,
								VecY,
								CUDA_C_64F,
								CUSPARSE_SPMV_ALG_DEFAULT,
								&bufferSize);
	cudaMalloc(&Buffer, bufferSize);
	cusparseSpMV_preprocess(	ssysparam->cuSparseHandle,
								CUSPARSE_OPERATION_NON_TRANSPOSE,
								&alpha2,
								matA,  // non-const descriptor supported
								VecX,  // non-const descriptor supported
								&beta2,
								VecY,
								CUDA_C_64F,
								CUSPARSE_SPMV_ALG_DEFAULT,
                            	Buffer);

    tvec<double> energy_h = fn_tvec_init_c<double> (3);

	cusparseMatDescr_t descrD;
	cusparseCreateMatDescr(&descrD);
	cusparseSetMatType(descrD, CUSPARSE_MATRIX_TYPE_GENERAL);
	cusparseSetMatIndexBase(descrD, CUSPARSE_INDEX_BASE_ZERO);
	int singularity;
	
	char saveStr[FILELEN];
	while ( iterator < iter_max )
	{
		/* calculate free energy and entropy gradient; */
		fn_calc_system_energy ( ssysparam, ssysparam->scbndv->rhoJCplx, energy, true );
		checkCudaErrors( cudaMemcpy(energy_h.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );

		if ( iterator%print_step == 0 )
		{
			massAbs = fn_obt_mass ( ssysparam, ssysparam->scbndv->rhoJCplx, mass );
			printf("\nIterator %d: step_size = %.6e \t res = %.10e", iterator, step_size, res);
			printf(" \t diffham = %.10e \t isDecay = %d\n", diffham, isDecay);
			printf("\t Laplace term: % .10e \t Nonlinear term: % .10e ", 
					energy_h.val[0], energy_h.val[1]);
			printf("\t hamilton = % .10e\n", energy_h.val[2]);
			printf("\t Mass: %.10e\n", massAbs);
		}
		hamilton = energy_h.val[2];
		diffham = hamilton - hamiltonOld;
		hamiltonOld = hamilton;

		/* set flag to check if the hamilton energy is decay; */
		if ( diffham < 0 )
			isDecay = 1;
		else
			isDecay = 0;

		fn_obt_iter_rhs ( ssysparam );

		/* 1.0/stepSize * iter_rho_rhs - iter_entropy_rhs */
		checkCudaErrors( cudaMemcpy(	iter_rhs.val, ssysparam->iter_rho_rhs.val, sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
		checkCudaErrors( cublasZdscal(	ssysparam->cuBlasHandle, rhsLen, &alpha1, iter_rhs.val, 1));
		alpha2.x = -1.0;
		checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, rhsLen, &alpha2, ssysparam->iter_entropy_rhs.val, 1, iter_rhs.val, 1) );

		
		// fn_cusolverSpZcsrlsvcholsvBatched ( iter_matrix_Z, ssysparam->iter_matrix, iter_rhs, rhoJCplxNew,
		// 										descrD, ssysparam->cuSolverHandle, nd, cplxReDofs, ssysparam->sGJPv->innSMatd0JJ.nnz );

		checkCudaErrors( cusolverSpZcsrlsvchol( ssysparam->cuSolverHandle, 
											rhsLen, ssysparam->iter_matrix.nnz, 
											descrD, 
											iter_matrix_Z.val, ssysparam->iter_matrix.IA, ssysparam->iter_matrix.JA, 
											iter_rhs.val,
											1e-6,  
											0,
											rhoJCplxNew.val, 
											&singularity) );

		/* rhoJCplxNew first nd, mass conservation */
		checkCudaErrors( cudaMemcpy(rhoJCplxNew.val, ssysparam->massVec.val, sizeof(cufftDoubleComplex)*nd, cudaMemcpyDeviceToDevice) );

		/* interact_grad * rhoJCplxNew,  sparseMat * denseVec */
		alpha2.x = 1.0;
		cusparseSpMV(   ssysparam->cuSparseHandle,
						CUSPARSE_OPERATION_NON_TRANSPOSE,
						&alpha2,
						matA,  
						VecX,  
						&beta2,
						VecY,
						CUDA_C_64F,
						CUSPARSE_SPMV_ALG_DEFAULT,
						Buffer);

		checkCudaErrors( cublasZdscal(	ssysparam->cuBlasHandle, rhsLen, &model_xi, ssysparam->grad_err.val, 1) );
	
		checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, rhsLen, &alpha2, ssysparam->iter_entropy_rhs.val, 1, ssysparam->grad_err.val, 1) );
		
		checkCudaErrors( cudaMemset(ssysparam->grad_err.val, 0, nd * sizeof(cufftDoubleComplex)) );

		res = fn_Ztvec_maxAbs ( ssysparam->grad_err );

		/* transpose rhoJCplxNew */
		checkCudaErrors( cublasZgeam(	ssysparam->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, cplxReDofs, nd,
										&alpha2, rhoJCplxNew.val, nd,
										&beta2, rhoJCplxNew.val, cplxReDofs, ssysparam->scbndv->rhoJCplx.val, cplxReDofs) );

		if ( (iterator % save_step) == 0 && iterator > 0)
			fn_disp_system_density (ssysparam, iterator);								

		iterator ++;
        if ( res < tol || fabs(diffham) < tolham )
			break;
	}


	/* output data about the stationary state; */
	fn_calc_system_energy ( ssysparam, ssysparam->scbndv->rhoJCplx, energy, false );
	checkCudaErrors( cudaMemcpy(energy_h.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
	hamilton = energy_h.val[2];
	printf("\n\t ***** the interface system\n");
	printf("\t ***** iterator = %d \t step size = %.6e\n", iterator, step_size);
	printf("\t ***** res = % .10e \t diffham = % .10e\n", res, diffham);
	printf("\t ***** Laplace term: % .15e,\t Nonlinear term: % .15e\n", 
			energy_h.val[0], energy_h.val[1]);
	printf("\t ***** hamilton = % .20e\n\n", energy_h.val[2]);

	checkCudaErrors( cudaFree(mass) );
	fn_tvec_free_g <cufftDoubleComplex> (rhoJCplxNew);
	fn_tvec_free_g <cufftDoubleComplex> (iter_rhs);
	fn_tvec_free_g <cufftDoubleComplex> (iter_matrix_Z);
	fn_tvec_free_c <double>				(energy_h); 	
	
	checkCudaErrors( cusparseDestroySpMat(matA) );
	checkCudaErrors( cusparseDestroyDnVec(VecX) );
	checkCudaErrors( cusparseDestroyDnVec(VecY) );
	
	checkCudaErrors( cusparseDestroyMatDescr(descrD) );
	checkCudaErrors( cudaFree(Buffer) );

	return iterator;
}



/**
 * \brief	Semi-implicit method;
 */
int fn_apg_method 	(	stu_system_param		*ssysparam,
						tvec<double>			energy,
						double					tol )
{
	double	tolham		= ssysparam->tolham;
	int		bbType	    = 1;					// the type of BB stepping size;
	double	step0	    = ssysparam->step_size;	// initial step size;
	double	step_min    = ssysparam->step_min;	// the lower bound of step size;
	double	step_max    = ssysparam->step_max;	// the upper bound of step size;
	int		iter_max	= ssysparam->iter_max;
	int		print_step	= ssysparam->print_step;
	int		save_step	= ssysparam->save_step;

	double	model_xi	= ssysparam->model_xi;
	double	model_tau   = ssysparam->model_tau;
	double	model_gamma = ssysparam->model_gamma;
	double	model_kappa = ssysparam->model_kappa;
	cufftDoubleComplex *mass;
	double massAbs;
    checkCudaErrors( cudaMalloc((void **)&mass, 1 * sizeof(cufftDoubleComplex)) );

	/* memory allocation; */
	int		nd	   = ssysparam->sGJPv->nd;
	int		xlen   = ssysparam->sGJPv->xlen;
	int cplxReDofs = ssysparam->cplxReDofs;	
	int Four_num   = ssysparam->Four_num;
	int	rhsLen	   = nd * cplxReDofs;
	int bndLen 	   = xlen * cplxReDofs;
	tvec <cufftDoubleComplex> rhoJCplxNew    = fn_tvec_init_g <cufftDoubleComplex> ( rhsLen );
	tvec <cufftDoubleComplex> rhoJCplxTrans  = fn_tvec_init_g <cufftDoubleComplex> ( rhsLen );
	tvec <cufftDoubleComplex> iter_rhs		 = fn_tvec_init_g <cufftDoubleComplex> ( rhsLen );
	tvec <cufftDoubleComplex> gradientOld	 = fn_tvec_init_g <cufftDoubleComplex> ( bndLen );

	/* temporary variables for APG method; */
	tvec <cufftDoubleComplex> rhoJCplxTmp0  = fn_tvec_init_g <cufftDoubleComplex> ( rhsLen );
	tvec <cufftDoubleComplex> rhoJCplxTmp1  = fn_tvec_init_g <cufftDoubleComplex> ( rhsLen );
	tvec <cufftDoubleComplex> rhoJCplxInp	= fn_tvec_init_g <cufftDoubleComplex> ( rhsLen );
	tvec <cufftDoubleComplex> rhoJCplxDiff  = fn_tvec_init_g <cufftDoubleComplex> ( cplxReDofs );
	tvec <cufftDoubleComplex> gradientDiff  = fn_tvec_init_g <cufftDoubleComplex> ( cplxReDofs );
	checkCudaErrors( cudaMemcpy( rhoJCplxTmp0.val, ssysparam->scbndv->rhoJCplx.val,
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
	checkCudaErrors( cudaMemcpy( rhoJCplxTmp1.val, ssysparam->scbndv->rhoJCplx.val,
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
	checkCudaErrors( cudaMemcpy( rhoJCplxInp.val, ssysparam->scbndv->rhoJCplx.val,
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
	
	/* initialization; */
	int iter_load = ssysparam->iter_load;
	int iterator = iter_load;
	double step_size = step0;
	int	status = 1;
	double res = 1.0;
	double hamilton, hamiltonOld, diffham;
	/* energy decay; */
	int reCount = 0;
	int isDecay = 1;
	hamiltonOld = 100.0;
	diffham		= 1.0;
	double energy_decay;
	tvec <double> energyNew		= fn_tvec_init_g<double> ( 3 );
	tvec <double> energy_h 		= fn_tvec_init_c<double> ( 3 );
	tvec <double> energyNew_h	= fn_tvec_init_c<double> ( 3 );
	fn_Dtvec_setValue ( energyNew, 0.0 );

	/* VecY = matA * VecX */
	cusparseSpMatDescr_t matA;
	cusparseCreateCsr( 	&matA, rhsLen, rhsLen,
						ssysparam->interact_grad.nnz,
						ssysparam->interact_grad.IA,
						ssysparam->interact_grad.JA,
						ssysparam->interact_grad.val,
						CUSPARSE_INDEX_32I,
						CUSPARSE_INDEX_32I,
						CUSPARSE_INDEX_BASE_ZERO,
						CUDA_R_64F);
	cusparseDnVecDescr_t VecX;
	cusparseDnVecDescr_t VecY;

	size_t bufferSize = 0;
    void *Buffer = NULL;
	cusparseCreateDnVec( 	&VecX,
							rhsLen,
							rhoJCplxNew.val,
							CUDA_C_64F );

	cusparseCreateDnVec( 	&VecY,
							rhsLen,
							ssysparam->grad_err.val,
							CUDA_C_64F );

	cuDoubleComplex alpha2 = {1.0, 0.0};
	cuDoubleComplex beta2  = {0.0, 0.0};
	cusparseSpMV_bufferSize( 	ssysparam->cuSparseHandle,
								CUSPARSE_OPERATION_NON_TRANSPOSE,
								&alpha2,
								matA,  // non-const descriptor supported
								VecX,  // non-const descriptor supported
								&beta2,
								VecY,
								CUDA_C_64F,
								CUSPARSE_SPMV_ALG_DEFAULT,
								&bufferSize);
	cudaMalloc(&Buffer, bufferSize);
	cusparseSpMV_preprocess(	ssysparam->cuSparseHandle,
								CUSPARSE_OPERATION_NON_TRANSPOSE,
								&alpha2,
								matA,  // non-const descriptor supported
								VecX,  // non-const descriptor supported
								&beta2,
								VecY,
								CUDA_C_64F,
								CUSPARSE_SPMV_ALG_DEFAULT,
                            	Buffer);

	double alpha1 = 1.0/step_size;
	double beta1  = model_xi;

	/* iter_matrix = beta * interact_grad + alpha * G0innd0JJ */
	tCSRmat<double> G0innd0JJ = fn_tCSRmat_init_g<double> (rhsLen, rhsLen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz);
	ssysparam->iter_matrix 	  = fn_tCSRmat_init_g<double> (rhsLen, rhsLen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz);
	int blockSize = 256;
    int numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
	kernel_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
													ssysparam->sGJPv->innSMatd0JJ.JA,	
													ssysparam->sGJPv->innSMatd0JJ.val,
													G0innd0JJ.IA,
													G0innd0JJ.JA,
													G0innd0JJ.val,
													nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
													cplxReDofs);
													
	checkCudaErrors( cudaMemcpy( ssysparam->iter_matrix.IA, G0innd0JJ.IA, sizeof(int)*(rhsLen+1), cudaMemcpyDeviceToDevice) );
	checkCudaErrors( cudaMemcpy( ssysparam->iter_matrix.JA, G0innd0JJ.JA, sizeof(int)*(G0innd0JJ.nnz), cudaMemcpyDeviceToDevice) );

	tvec<cufftDoubleComplex> iter_matrix_Z  = fn_tvec_init_g <cufftDoubleComplex> ( ssysparam->iter_matrix.nnz );
	
	/* parameters for Nesterov accelerated method; */
	double	theta = 1.0;
	double	q	  = 0.0;

	/* parameters for inexact linear search; */
	bool	isBreak = true;
	double	rho		= 0.5 * (sqrt(5) - 1.0);
	double	delta	= 1.0e-14;
	cufftDoubleComplex *bbTmp0, *bbTmp1, *bbStep_g;
	cufftDoubleComplex bbStep;
	cudaMalloc((void **)&bbTmp0, 	1 * sizeof(cufftDoubleComplex));
	cudaMalloc((void **)&bbTmp1, 	1 * sizeof(cufftDoubleComplex));
	cudaMalloc((void **)&bbStep_g,  1 * sizeof(cufftDoubleComplex));

	char saveStr[FILELEN];

	cusparseMatDescr_t descrD;
	cusparseCreateMatDescr(&descrD);
	cusparseSetMatType(descrD, CUSPARSE_MATRIX_TYPE_GENERAL);
	cusparseSetMatIndexBase(descrD, CUSPARSE_INDEX_BASE_ZERO);
	int singularity;

	while ( iterator < iter_max )
	{
		/* calculate free energy and entropy gradient; */
		fn_calc_system_energy ( ssysparam, ssysparam->scbndv->rhoJCplx, energy, true );
		checkCudaErrors( cudaMemcpy(energy_h.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
		hamilton = energy_h.val[2];

		/* estimate the time stepping size by BB method; */
		if ( iterator > 0 )
		{
			/* difference of order parameters; */
			fn_diff_weight_rhoJCplx ( ssysparam, rhoJCplxTmp1, 
										rhoJCplxTmp0, rhoJCplxDiff );
			fn_diff_weight_gradient ( ssysparam, ssysparam->sfftv->gradient, 
										gradientOld, gradientDiff );

			/* calculate BB stepping size; */
			if ( bbType == 1 )
			{
				/* BB stepping size (type 1); */
				checkCudaErrors( cublasZdotu( 	ssysparam->cuBlasHandle, cplxReDofs, rhoJCplxDiff.val, 1, rhoJCplxDiff.val, 1, bbTmp0 ));
				checkCudaErrors( cublasZdotu( 	ssysparam->cuBlasHandle, cplxReDofs, rhoJCplxDiff.val, 1, gradientDiff.val, 1, bbTmp1 ));
			}
			else
			{
				/* BB stepping size (type 2); */
				checkCudaErrors( cublasZdotu( 	ssysparam->cuBlasHandle, cplxReDofs, rhoJCplxDiff.val, 1, gradientDiff.val, 1, bbTmp0 ));
				checkCudaErrors( cublasZdotu( 	ssysparam->cuBlasHandle, cplxReDofs, gradientDiff.val, 1, gradientDiff.val, 1, bbTmp1 ));
			}
			kernel_complex_divide <<<1,1>>> ( bbTmp0, bbTmp1, bbStep_g ); // bbStep = bbTmp0 / bbTmp1;
			checkCudaErrors( cudaMemcpy( &bbStep, bbStep_g, 1 * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost) );
			step_size  = fabs ( bbStep.x );

			/* 'step_size' must belong to the region [step_min, step_max]; */
			step_size  = ( step_size > step_min ? step_size : step_min );
			step_size  = ( step_size < step_max ? step_size : step_max );
			isBreak = false;
		}

		fn_obt_iter_rhs ( ssysparam );

		/* search time stepping size for energy decay; */
		while ( true )
		{
			/* adopt the minimal stepping size and then break recurrence; */
			if ( step_size <= step_min )
			{
				step_size  = step_min;
				isBreak = true;
			}
			
			alpha1 = 1.0/step_size;

			/* iter_matrix = alpha * G0innd0JJ + beta * interact_grad */
			checkCudaErrors( cudaMemcpy( ssysparam->iter_matrix.val, G0innd0JJ.val, sizeof(double)*(G0innd0JJ.nnz), cudaMemcpyDeviceToDevice) );

			numBlocks = (rhsLen + blockSize - 1) / blockSize;
			kernel_CSRmat_add <<<numBlocks, blockSize>>> (	ssysparam->interact_grad.IA,
															ssysparam->interact_grad.JA, 
															ssysparam->interact_grad.val, 
															ssysparam->iter_matrix.IA,
															ssysparam->iter_matrix.JA,
															ssysparam->iter_matrix.val,
															beta1, alpha1, rhsLen);

			numBlocks = (ssysparam->iter_matrix.nnz + blockSize - 1) / blockSize;
			kernel_tvec_D2Z <<<numBlocks,  blockSize>>>( ssysparam->iter_matrix.val, iter_matrix_Z.val, ssysparam->iter_matrix.nnz);

			/* 1.0/stepSize * iter_rho_rhs - iter_entropy_rhs */
			checkCudaErrors( cudaMemcpy(	iter_rhs.val, ssysparam->iter_rho_rhs.val, sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
			checkCudaErrors( cublasZdscal(	ssysparam->cuBlasHandle, rhsLen, &alpha1, iter_rhs.val, 1));
			alpha2.x = -1.0;
			checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, rhsLen, &alpha2, ssysparam->iter_entropy_rhs.val, 1, iter_rhs.val, 1) );

			// fn_cusolverSpZcsrlsvcholsvBatched ( iter_matrix_Z, ssysparam->iter_matrix, iter_rhs, rhoJCplxNew,
			// 									descrD, ssysparam->cuSolverHandle, nd, cplxReDofs, ssysparam->sGJPv->innSMatd0JJ.nnz );

			checkCudaErrors( cusolverSpZcsrlsvchol( ssysparam->cuSolverHandle, 
												rhsLen, ssysparam->iter_matrix.nnz, 
												descrD, 
												iter_matrix_Z.val, ssysparam->iter_matrix.IA, ssysparam->iter_matrix.JA, 
												iter_rhs.val,
												1e-6,  
												0,
												rhoJCplxNew.val, 
												&singularity) );

			/* rhoJCplxNew first nd, mass conservation */
			checkCudaErrors( cudaMemcpy(rhoJCplxNew.val, ssysparam->massVec.val, sizeof(cufftDoubleComplex)*nd, cudaMemcpyDeviceToDevice) );

			/* transpose rhoJCplxNew, rows and cols of "rhoJCplxTrans" = "rhoJCplx"*/
			alpha2.x = 1.0;
			checkCudaErrors( cublasZgeam(	ssysparam->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, cplxReDofs, nd,
											&alpha2, rhoJCplxNew.val, nd,
											&beta2, rhoJCplxNew.val, cplxReDofs, rhoJCplxTrans.val, cplxReDofs) );

			
			/* compute energy about the temporary order parameter; */
			fn_calc_system_energy ( ssysparam, rhoJCplxTrans, energyNew, false );
			checkCudaErrors( cudaMemcpy(energyNew_h.val, energyNew.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );

			/* ensure enough energy decay; */
			fn_diff_weight_rhoJCplx ( ssysparam, rhoJCplxTrans, ssysparam->scbndv->rhoJCplx, rhoJCplxDiff );

			checkCudaErrors( cublasDznrm2(	ssysparam->cuBlasHandle, cplxReDofs, rhoJCplxDiff.val, 1, &energy_decay) );

			energy_decay = energy_h.val[2] - energyNew_h.val[2] - delta * energy_decay;

			if ( energy_decay <= 0 && !isBreak )
				step_size *= rho;
			else
				break;
		}

		if ( (iterator % save_step) == 0 && iterator > 0)
			fn_disp_system_density (ssysparam, iterator);

		/* copy gradient values; must be before gradient error calculation; */
		checkCudaErrors( cudaMemcpy(gradientOld.val, ssysparam->sfftv->gradient.val, 
									sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );
		
		/* interact_grad * rhoJCplxNew,  sparseMat * denseVec */
		alpha2.x = 1.0;
		checkCudaErrors( cusparseSpMV( ssysparam->cuSparseHandle,
						CUSPARSE_OPERATION_NON_TRANSPOSE,
						&alpha2,
						matA,  
						VecX,  
						&beta2,
						VecY,
						CUDA_C_64F,
						CUSPARSE_SPMV_ALG_DEFAULT,
						Buffer) );

		checkCudaErrors( cublasZdscal(	ssysparam->cuBlasHandle, rhsLen, &model_xi, ssysparam->grad_err.val, 1) );
	
		checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, rhsLen, &alpha2, ssysparam->iter_entropy_rhs.val, 1, ssysparam->grad_err.val, 1) );
		
		checkCudaErrors( cudaMemset(ssysparam->grad_err.val, 0, nd * sizeof(cufftDoubleComplex)) );

		res = fn_Ztvec_maxAbs ( ssysparam->grad_err );

		/* compute the difference between the hamilton energies of two adjoin steps; */
		diffham = hamilton - hamiltonOld;
		hamiltonOld = hamilton;

		if ( iterator%print_step == 0 )
		{
			massAbs = fn_obt_mass ( ssysparam, ssysparam->scbndv->rhoJCplx, mass );
			printf("\nIterator %d: step_size = %.6e \t res = %.10e", iterator, step_size, res);
			printf(" \t diffham = %.10e \t isDecay = %d\n", diffham, isDecay);
			printf("\t Laplace term: % .10e \t Nonlinear term: % .10e ", 
					energy_h.val[0], energy_h.val[1]);
			printf("\t hamilton = % .10e\n", energy_h.val[2]);
			printf("\t Mass: %.10e \t theta: %.10e\n", massAbs, theta);
		}
		
		/* restart if energy is not decay; */
		if ( diffham < 0 )
		{
			/* set flag to check if the hamilton energy is decay; */
			isDecay = 1;
            /* the parameter for Lagrange extrapolation; */
			double theta2 = pow(theta, 2);
            double thetaTmp = -0.5*(theta2-q) + sqrt(0.25*pow(theta2-q,2) + theta2);
            double beta = theta*(1.0-theta) / (theta2+thetaTmp);
            theta = thetaTmp;
            /* Interpolation; */
			checkCudaErrors( cudaMemcpy(rhoJCplxInp.val, rhoJCplxTrans.val, 
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );

			/* rhoJCplxInp = -beta*rhoJCplx + (1+beta)*rhoJCplxTrans */
			alpha1 = 1.0+beta;
			checkCudaErrors( cublasZdscal(	ssysparam->cuBlasHandle, rhsLen, &alpha1, rhoJCplxInp.val, 1) );
			alpha2.x = -beta;
			checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, rhsLen, &alpha2, ssysparam->scbndv->rhoJCplx.val, 1, 
																					rhoJCplxInp.val, 1) );										
		}
		else
		{
			/* set flag to check if the hamilton energy is decay; */
			isDecay = 0;
			/* restart; */
            theta = 1.0;
			checkCudaErrors( cudaMemcpy(rhoJCplxInp.val, rhoJCplxTrans.val, 
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
			printf("--> restart\n");
			reCount ++ ;
		}

		iterator ++;
		if ( res < tol || fabs(diffham) < tolham)
		{
			if ( tol == ssysparam->bdf_tol )
			{
				ssysparam->scbndv->rhoJCplxOld = fn_tvec_init_g <cufftDoubleComplex> (rhsLen);
				checkCudaErrors( cudaMemcpy(ssysparam->scbndv->rhoJCplxOld.val, ssysparam->scbndv->rhoJCplx.val, 
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
			}
			/* update 'rhoJCplx'; * transpose for consistency; */
			checkCudaErrors( cudaMemcpy(ssysparam->scbndv->rhoJCplx.val, rhoJCplxTrans.val, 
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
			break;
		}
		if ( reCount > 20 )
		{
			checkCudaErrors( cudaMemcpy(ssysparam->scbndv->rhoJCplx.val, rhoJCplxTrans.val, 
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
			break;
		}

		/* update 'rhoJCplx'; * transpose for consistency; */
		checkCudaErrors( cudaMemcpy(ssysparam->scbndv->rhoJCplx.val, rhoJCplxTrans.val, 
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
		
		/* update 'rhoJCplxTmp0', 'rhoJCplxTmp1'; */
		checkCudaErrors( cudaMemcpy(rhoJCplxTmp0.val, rhoJCplxTmp1.val, 
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
		checkCudaErrors( cudaMemcpy(rhoJCplxTmp1.val, rhoJCplxInp.val, 
									sizeof(cufftDoubleComplex)*rhsLen, cudaMemcpyDeviceToDevice) );
						
	}



	/* output data about the stationary state; */
	fn_calc_system_energy ( ssysparam, ssysparam->scbndv->rhoJCplx, energy, false );
	checkCudaErrors( cudaMemcpy(energy_h.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
	hamilton = energy_h.val[2];
	printf("\n\t ***** the interface system\n");
	printf("\t ***** iterator = %d\n", iterator);
	printf("\t ***** res = % .10e \t diffham = % .10e\n", res, diffham);
	printf("\t ***** Laplace term: % .15e,\t Nonlinear term: % .15e\n", 
			energy_h.val[0], energy_h.val[1]);
	printf("\t ***** hamilton = % .20e\n\n", energy_h.val[2]);


	checkCudaErrors( cudaFree(mass) );
	fn_tvec_free_g <cufftDoubleComplex> (rhoJCplxNew);
	fn_tvec_free_g <cufftDoubleComplex> (rhoJCplxTrans);
	fn_tvec_free_g <cufftDoubleComplex> (iter_rhs);
	fn_tvec_free_g <cufftDoubleComplex> (iter_matrix_Z);
	fn_tvec_free_g <cufftDoubleComplex> (gradientOld);
	fn_tvec_free_g <cufftDoubleComplex> (rhoJCplxTmp0);
	fn_tvec_free_g <cufftDoubleComplex> (rhoJCplxTmp1);
	fn_tvec_free_g <cufftDoubleComplex> (rhoJCplxInp);
	fn_tvec_free_g <cufftDoubleComplex> (rhoJCplxDiff);
	fn_tvec_free_g <cufftDoubleComplex> (gradientDiff);

	fn_tCSRmat_free_g <double> (G0innd0JJ);

	fn_tvec_free_g <double> (energyNew);
	fn_tvec_free_c <double> (energy_h);
	fn_tvec_free_c <double> (energyNew_h);
	
	checkCudaErrors( cudaFree(bbTmp0) );
	checkCudaErrors( cudaFree(bbTmp1) );
	checkCudaErrors( cudaFree(bbStep_g) );
	
	checkCudaErrors( cusparseDestroySpMat(matA) );
	checkCudaErrors( cusparseDestroyDnVec(VecX) );
	checkCudaErrors( cusparseDestroyDnVec(VecY) );
	checkCudaErrors( cusparseDestroyMatDescr(descrD) );
	checkCudaErrors( cudaFree(Buffer) );

	return iterator;
}

