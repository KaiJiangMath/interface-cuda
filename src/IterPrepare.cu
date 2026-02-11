/*! \file	IterPrepare.cu
 *
 * \brief	Preparation for the calculation of stable interface structure;
 */

#include "Data.h"
#include "Head.h"
#include "DataOperators.h"
#include "Mytimer.h"
#include "Functs.h"

/**
 * \brief	Initialization and preparation;
 */
void fn_iter_prepare		(	stu_system_param		*ssysparam )
{
	printf(" <========== Preparation for the calculation of ");
	printf("stable interface structure ==========> \n\n");
	checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

    /* calculate 'Gsquare'; */
	fn_obt_system_Gsquare ( ssysparam );

    /* calculate the interaction potential operator; */
	fn_obt_interact_grad ( ssysparam );

    /* calculate the interaction potential operator on the boundaries; */
	fn_obt_interact_bnd_grad ( ssysparam );
	
	/* memory allocation; */
	fn_system_cufft_memory_allocation ( ssysparam );

	double	desir_mass	= 0.0;
	double	TOL			= 1.0e-8;
	int 			nd 	= ssysparam->sGJPv->nd;
	int 	cplxReDofs  = ssysparam->cplxReDofs;
    /* memory allocation; */
	cufftDoubleComplex *mass;
    double massAbs;
    cudaMalloc((void **)&mass, 1 * sizeof(cufftDoubleComplex));
    ssysparam->massVec = fn_tvec_init_g <cufftDoubleComplex> ( nd );

	int blockSize = 256;
    int numBlocks = (nd + blockSize - 1) / blockSize;

    /* preparation for mass conservation; */
    if ( ssysparam->iter_load <= 0 ) // generate new mass vector;
	{
        /* mass constraint; */
		massAbs = fn_obt_mass ( ssysparam, ssysparam->scbndv->rhoJCplx, mass );
		printf("---> Mass before maintaining process: %.10e\n", massAbs);
        massAbs = fn_reach_mass ( ssysparam, ssysparam->scbndv->rhoJCplx, mass, desir_mass, TOL );
        printf("---> Mass after  maintaining process: %.10e\n", massAbs);

        kernel_obt_firstColumn <<<numBlocks, blockSize>>> ( ssysparam->scbndv->rhoJCplx.val, 
                                                            ssysparam->massVec.val, nd, cplxReDofs);
    }

	checkCudaErrors( cudaFree(mass) );

	fn_Ztvec_save(ssysparam->massVec, "massVec.dat");
	fn_DtCSRmat_save (ssysparam->interact_grad, "interact_grad.dat");
	fn_Ztvec_save (ssysparam->interact_bnd_grad, "interact_bnd_grad.dat");

	checkCudaErrors( cudaDeviceSynchronize() );
    timer.pause();
	printf("\n\t ***** time cost of preparation: %f seconds *****\n\n", 
			timer.get_current_time());
}


/**
 * \brief	memory allocation for FFTW in the calculation of the interface system;
 */
void fn_system_cufft_memory_allocation ( stu_system_param	*ssysparam )
{
	int	xlen	 = ssysparam->sGJPv->xlen;
	int cplxDofs = ssysparam->cplxReDofs;
	int dimCpt	 = ssysparam->dimReCpt;
	int	Four_num = ssysparam->Four_num;
	
	int	nd		= ssysparam->sGJPv->nd;
	int	rhsLen	= cplxDofs * nd;
	int	bndLen	= cplxDofs * xlen;
	ssysparam->iter_rho_rhs			= fn_tvec_init_g <cufftDoubleComplex> ( rhsLen );
	ssysparam->iter_entropy_rhs		= fn_tvec_init_g <cufftDoubleComplex> ( rhsLen );
	ssysparam->grad_err				= fn_tvec_init_g <cufftDoubleComplex> ( rhsLen );

	ssysparam->sfftv->rhoCplx   = fn_tvec_init_g<cufftDoubleComplex> ( bndLen );
	ssysparam->sfftv->fftw_Ctmp = fn_tvec_init_g<cufftDoubleComplex> ( bndLen );
	ssysparam->sfftv->fftw_Rtmp = fn_tvec_init_g<cufftDoubleComplex> ( bndLen );
	ssysparam->sfftv->quadTerm  = fn_tvec_init_g<cufftDoubleComplex> ( bndLen );
	ssysparam->sfftv->cubTerm   = fn_tvec_init_g<cufftDoubleComplex> ( bndLen );
	ssysparam->sfftv->quarTerm  = fn_tvec_init_g<cufftDoubleComplex> ( bndLen );
	ssysparam->sfftv->gradient  = fn_tvec_init_g<cufftDoubleComplex> ( bndLen );

	checkCudaErrors( cublasCreate_v2(&ssysparam->sfftv->cuBlasHandle) );

	/* cufft plan*/
	if (dimCpt == 2)
	{
		/*----------input-----------*/
		int rank = dimCpt;
		int istride = 1;
		int idist = cplxDofs;

		/*----------output-----------*/
		int ostride = 1;
		int odist = cplxDofs; 
		int batch = xlen;
		int n[dimCpt] = {Four_num, Four_num};
		int inembed[dimCpt + 1] = {xlen, Four_num, Four_num};
		int onembed[dimCpt + 1] = {xlen, Four_num, Four_num};
		cufftPlanMany(&ssysparam->sfftv->cufftPlan, rank, n, inembed, istride, idist, onembed, ostride, odist, CUFFT_Z2Z, batch);
	}
	else if (dimCpt == 3)
	{
		/*----------input-----------*/
		int rank = dimCpt;
		int istride = 1;
		int idist = cplxDofs;

		/*----------output-----------*/
		int ostride = 1;
		int odist = cplxDofs; 
		int batch = xlen;
		int n[dimCpt] = {Four_num, Four_num, Four_num};
		int inembed[dimCpt + 1] = {xlen, Four_num, Four_num, Four_num};
		int onembed[dimCpt + 1] = {xlen, Four_num, Four_num, Four_num};
		cufftPlanMany(&ssysparam->sfftv->cufftPlan, rank, n, inembed, istride, idist, onembed, ostride, odist, CUFFT_Z2Z, batch);
	}
	else if (dimCpt == 4)
	{
		/*--------------------------------------------*/
    	/*   step 1: perform 2D FFT on (dim3, dim4);  */
		/*--------------------------------------------*/
        int rank1 = 2;
        int n1[2] = {Four_num, Four_num}; 		// dimensions of each 2D FFT;
        
        /* input layout; */
        int inembed1[2] = {Four_num, Four_num}; // actual data dimensions;
        int istride1 = 1; 						// continuous memory access;
        int idist1 = Four_num * Four_num; 		// size of a single 2D matrix;
		int batch1 = xlen * Four_num* Four_num; // total number of batches;

		/*-----------------------------------------*/
    	/* step 2: Perform 2D FFT on (dim1, dim2); */
		/*-----------------------------------------*/
        // int rank2 = 2;
        // int n2[2] = {Four_num, Four_num}; 		// new FFT dimensions;
        
        // /* new memory layout parameters (note: data view has changed); */
        // int inembed2[2] = {Four_num, Four_num};
        // int istride2 = Four_num * Four_num; 	// key parameter: strided access;
        // int idist2 = 1; 						// distance between elements in a single matrix;
		// int batch2 = xlen * Four_num* Four_num; // new number of batches;
        
		/* create plan; */
        cufftPlanMany(&ssysparam->sfftv->cufftPlan, rank1, n1,
                     inembed1, istride1, idist1, 		// input layout;
                     inembed1, istride1, idist1, 		// output layout (in-place computation);
                     CUFFT_Z2Z, 
                     batch1); 							// total number of batches;

        // cufftPlanMany(&ssysparam->sfftv->cufftPlan2, rank2, n2,
        //              inembed2, istride2, idist2,		
        //              inembed2, istride2, idist2,
        //              CUFFT_Z2Z,
        //              batch2);
	}
	else
		printf("dimReCpt = %d is not supported!\n", dimCpt);
}




/**
 * \brief	Calculate the interaction potential operator on the boundaries;
 *			(\lap+1)^2 for LB;
 *			(\lap+1)^2 (\lap+q^2)^2 for LP;
 *
 */
void fn_obt_interact_bnd_grad ( stu_system_param	*ssysparam )
{
	int xlen	 = ssysparam->scbndv->xlen;
	int cplxDofs = ssysparam->scbndv->cplxDofs;
	int bndLen	 = xlen * cplxDofs;
	ssysparam->interact_bnd_grad = fn_tvec_init_g <cufftDoubleComplex> ( bndLen );


	if ( strcmp(model_type, "LB") == 0 )
	{
		tvec<double> pk4 		= fn_tvec_init_g <double> ( cplxDofs );
		tvec<double> coeff0 	= fn_tvec_init_g <double> ( cplxDofs );
		tvec<double> coeff2 	= fn_tvec_init_g <double> ( cplxDofs );

		tvec<cufftDoubleComplex> coeff0_Z 	= fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
		tvec<cufftDoubleComplex> coeff2_Z 	= fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
		tvec<cufftDoubleComplex> tmp 		= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );

		fn_Dtvec_order		( ssysparam->sfftv->Gsquare, pk4, 2 );
		fn_Dtvec_setValue	( coeff0, 1.0 );
		fn_Dtvec_setValue	( coeff2, 2.0);
		
		/* -2*Gsquare + 2 */
		double alpha = -2.0;
		checkCudaErrors( cublasDaxpy(ssysparam->cuBlasHandle, cplxDofs, &alpha, ssysparam->sfftv->Gsquare.val, 1, coeff0.val, 1) );
		checkCudaErrors( cublasDaxpy(ssysparam->cuBlasHandle, cplxDofs, &alpha, ssysparam->sfftv->Gsquare.val, 1, coeff2.val, 1) );
		alpha = 1.0;
		checkCudaErrors( cublasDaxpy(ssysparam->cuBlasHandle, cplxDofs, &alpha, pk4.val, 1, coeff0.val, 1) );
		fn_tvec_D2Z ( coeff0, coeff0_Z);
		fn_tvec_D2Z ( coeff2, coeff2_Z);

		checkCudaErrors( cublasZdgmm(ssysparam->cuBlasHandle, CUBLAS_SIDE_LEFT, cplxDofs, xlen, 
						ssysparam->scbndv->d0bnd.val, cplxDofs, coeff0_Z.val, 1, ssysparam->interact_bnd_grad.val, cplxDofs) );
		checkCudaErrors( cublasZdgmm(ssysparam->cuBlasHandle, CUBLAS_SIDE_LEFT, cplxDofs, xlen, 
						ssysparam->scbndv->d2bnd.val, cplxDofs, coeff2_Z.val, 1, tmp.val, cplxDofs) );
		
		cuDoubleComplex alpha2 = {1.0, 0.0};
		checkCudaErrors( cublasZaxpy(ssysparam->cuBlasHandle, bndLen, &alpha2, tmp.val, 1, ssysparam->interact_bnd_grad.val, 1) );

		fn_tvec_free_g <double> ( pk4 );
		fn_tvec_free_g <double> ( coeff0 );
		fn_tvec_free_g <double> ( coeff2 );
		fn_tvec_free_g <cufftDoubleComplex> ( coeff0_Z );
		fn_tvec_free_g <cufftDoubleComplex> ( coeff2_Z );
		fn_tvec_free_g <cufftDoubleComplex> ( tmp );
	}
	else if ( strcmp(model_type, "LP") == 0 )
	{
		double q = ssysparam->scale_val_c[1];
		double q2 = pow(q, 2);
		double q4 = pow(q2, 2);
		double coeffTmp0 = 2.0 * (q2 + 1.0);
		double coeffTmp1 = q4 + 4.0*q2 + 1.0;
		double coeffTmp2 = 2.0 * (q4 + q2);

		tvec<cufftDoubleComplex> coeff0 	= fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
		tvec<cufftDoubleComplex> coeff2 	= fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
		tvec<cufftDoubleComplex> coeff4 	= fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
		tvec<cufftDoubleComplex> coeff6 	= fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
		tvec<cufftDoubleComplex> tmp 		= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );

		int blockSize = 256;
    	int numBlocks = (cplxDofs + blockSize - 1) / blockSize;

		kernel_obt_interact_bnd_grad_coeff <<<numBlocks, blockSize>>> ( coeff0.val, coeff2.val, coeff4.val, coeff6.val, 
																		ssysparam->sfftv->Gsquare.val, 
																		cplxDofs, coeffTmp0, coeffTmp1, coeffTmp2, q4 );

		cuDoubleComplex alpha2 = {1.0, 0.0};
		checkCudaErrors( cublasZdgmm(ssysparam->cuBlasHandle, CUBLAS_SIDE_LEFT, cplxDofs, xlen, 
						ssysparam->scbndv->d0bnd.val, cplxDofs, coeff0.val, 1, ssysparam->interact_bnd_grad.val, cplxDofs) );

		checkCudaErrors( cublasZdgmm(ssysparam->cuBlasHandle, CUBLAS_SIDE_LEFT, cplxDofs, xlen, 
						ssysparam->scbndv->d2bnd.val, cplxDofs, coeff2.val, 1, tmp.val, cplxDofs) );
		checkCudaErrors( cublasZaxpy(ssysparam->cuBlasHandle, bndLen, &alpha2, tmp.val, 1, ssysparam->interact_bnd_grad.val, 1) );

		checkCudaErrors( cublasZdgmm(ssysparam->cuBlasHandle, CUBLAS_SIDE_LEFT, cplxDofs, xlen, 
						ssysparam->scbndv->d4bnd.val, cplxDofs, coeff4.val, 1, tmp.val, cplxDofs) );
		checkCudaErrors( cublasZaxpy(ssysparam->cuBlasHandle, bndLen, &alpha2, tmp.val, 1, ssysparam->interact_bnd_grad.val, 1) );

		checkCudaErrors( cublasZdgmm(ssysparam->cuBlasHandle, CUBLAS_SIDE_LEFT, cplxDofs, xlen, 
						ssysparam->scbndv->d6bnd.val, cplxDofs, coeff6.val, 1, tmp.val, cplxDofs) );
		checkCudaErrors( cublasZaxpy(ssysparam->cuBlasHandle, bndLen, &alpha2, tmp.val, 1, ssysparam->interact_bnd_grad.val, 1) );


		fn_tvec_free_g <cufftDoubleComplex> ( coeff0 );
		fn_tvec_free_g <cufftDoubleComplex> ( coeff2 );
		fn_tvec_free_g <cufftDoubleComplex> ( coeff4 );
		fn_tvec_free_g <cufftDoubleComplex> ( coeff6 );
		fn_tvec_free_g <cufftDoubleComplex> ( tmp );
	}
	else
	{
		printf("Error use 'fn_obt_interact_bnd_grad'\n");
		printf("'model_type' %s out of consideration.\n", model_type);
	}
}


__global__ void kernel_obt_interact_bnd_grad_coeff ( 	cufftDoubleComplex 	*coeff0, 
														cufftDoubleComplex 	*coeff2, 
														cufftDoubleComplex 	*coeff4, 
														cufftDoubleComplex 	*coeff6,
														double 				*Gsquare,
														int 				cplxDofs, 
														double 				coeffTmp0, 
														double 				coeffTmp1, 
														double 				coeffTmp2, 
														double 				q4 )
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < cplxDofs)
	{
		coeff0[idx].x = q4 - coeffTmp2*Gsquare[idx] + coeffTmp1*pow(Gsquare[idx],2) - coeffTmp0*pow(Gsquare[idx],3) + pow(Gsquare[idx],4);
		coeff0[idx].y = 0.0;

		coeff2[idx].x = coeffTmp2 - 2.0*coeffTmp1*Gsquare[idx] + 3.0*coeffTmp0*pow(Gsquare[idx],2) - 4.0*pow(Gsquare[idx],3);
		coeff2[idx].y = 0.0;

		coeff4[idx].x = coeffTmp1 - 3.0*coeffTmp0*Gsquare[idx] + 6.0*pow(Gsquare[idx],2);
		coeff4[idx].y = 0.0;

		coeff6[idx].x = coeffTmp0 - 4.0*Gsquare[idx];
		coeff6[idx].y = 0.0;
	}
}




/**
 * \brief	Calculate the interaction potential operator;
 *			(\lap+1)^2 for LB;
 *			(\lap+1)^2 (\lap+q^2)^2 for LP;
 *
 */
void fn_obt_interact_grad ( stu_system_param	*ssysparam )
{
	int	cplxReDofs = ssysparam->cplxReDofs;
	int	nd	 = ssysparam->sGJPv->nd;	// innSMatdsJJ: [nd, nd];
	int	xlen = ssysparam->sGJPv->xlen;
	int rhslen = cplxReDofs * nd;

	ssysparam->interact_grad = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz);

	checkCudaErrors( cublasCreate_v2(&ssysparam->cuBlasHandle) );
	checkCudaErrors( cusparseCreate(&ssysparam->cuSparseHandle) );
	checkCudaErrors( cusolverSpCreate(&ssysparam->cuSolverHandle) );

    int blockSize = 256;
    int numBlocks;

	if ( strcmp( model_type, "LB" ) == 0 )
	{
		/* calculate (\lap+1)^2 with its expansion for LB model; */
		/* interact_grad = G0innd2JJ + 2*G1innd1JJ + G2innd0JJ - 2*G0innd1JJ - 2*G1innd0JJ + G0innd0JJ */
		
		/* ssysparam->interact_grad = - 2*G1innd0JJ + G0innd0JJ */
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
                                                                ssysparam->sGJPv->innSMatd0JJ.JA,	
                                                                ssysparam->sGJPv->innSMatd0JJ.val,
                                                                ssysparam->interact_grad.IA,
                                                                ssysparam->interact_grad.JA,
                                                                ssysparam->interact_grad.val,
                                                                ssysparam->sfftv->Gsquare.val,
                                                                nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
                                                                cplxReDofs, 0);

		tCSRmat<double> G1innd0JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz);
		/* G1innd0JJ */
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
																ssysparam->sGJPv->innSMatd0JJ.JA,	
																ssysparam->sGJPv->innSMatd0JJ.val,
																G1innd0JJ.IA,
																G1innd0JJ.JA,
																G1innd0JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
																cplxReDofs, 1);

		
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G1innd0JJ.IA, 
														G1innd0JJ.JA, 
														G1innd0JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														-2.0, 1.0, rhslen);							
		fn_tCSRmat_free_g<double> ( G1innd0JJ );


		/* interact_grad = - 2*G0innd1JJ - 2*G1innd0JJ + G0innd0JJ */
		tCSRmat<double> G0innd1JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd1JJ.nnz);
		/* G0innd1JJ */
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd1JJ.IA,
																ssysparam->sGJPv->innSMatd1JJ.JA,	
																ssysparam->sGJPv->innSMatd1JJ.val,
																G0innd1JJ.IA,
																G0innd1JJ.JA,
																G0innd1JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd1JJ.nnz,
																cplxReDofs, 0);	

		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G0innd1JJ.IA, 
														G0innd1JJ.JA, 
														G0innd1JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														-2.0, 1.0, rhslen);

		fn_tCSRmat_free_g<double> ( G0innd1JJ );

		/* interact_grad = G2innd0JJ - 2*G0innd1JJ - 2*G1innd0JJ + G0innd0JJ */
		tCSRmat<double> G2innd0JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz);
		/* G2innd0JJ */
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
																ssysparam->sGJPv->innSMatd0JJ.JA,	
																ssysparam->sGJPv->innSMatd0JJ.val,
																G2innd0JJ.IA,
																G2innd0JJ.JA,
																G2innd0JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
																cplxReDofs, 2);	

		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G2innd0JJ.IA, 
														G2innd0JJ.JA, 
														G2innd0JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														1.0, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G2innd0JJ );


		/* interact_grad = 2*G1innd1JJ + G2innd0JJ - 2*G0innd1JJ - 2*G1innd0JJ + G0innd0JJ */
		tCSRmat<double> G1innd1JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd1JJ.nnz);
		/* G1innd1JJ */
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd1JJ.IA,
                                                                ssysparam->sGJPv->innSMatd1JJ.JA,	
                                                                ssysparam->sGJPv->innSMatd1JJ.val,
                                                                G1innd1JJ.IA,
                                                                G1innd1JJ.JA,
                                                                G1innd1JJ.val,
                                                                ssysparam->sfftv->Gsquare.val,
                                                                nd, nd, ssysparam->sGJPv->innSMatd1JJ.nnz,
                                                                cplxReDofs, 1);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G1innd1JJ.IA, 
														G1innd1JJ.JA, 
														G1innd1JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														2.0, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G1innd1JJ );

		/* interact_grad = G0innd2JJ + 2*G1innd1JJ + G2innd0JJ - 2*G0innd1JJ - 2*G1innd0JJ + G0innd0JJ */
		tCSRmat<double> G0innd2JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd2JJ.nnz);
		/* G0innd2JJ */
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd2JJ.IA,
                                                                ssysparam->sGJPv->innSMatd2JJ.JA,
                                                                ssysparam->sGJPv->innSMatd2JJ.val,
                                                                G0innd2JJ.IA,
                                                                G0innd2JJ.JA,
                                                                G0innd2JJ.val,
                                                                ssysparam->sfftv->Gsquare.val,
                                                                nd, nd, ssysparam->sGJPv->innSMatd2JJ.nnz,
                                                                cplxReDofs, 0);																	
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G0innd2JJ.IA, 
														G0innd2JJ.JA, 
														G0innd2JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														1.0, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G0innd2JJ );
		
	}
	else if ( strcmp( model_type, "LP" ) == 0 )
	{
		/* calculate (\lap+1)^2 (\lap+q^2)^2 with its expansion for LP model; */
		/* eight order; */
		
		/* addition result; */
		double q = ssysparam->scale_val_c[1];
		double q2 = pow(q, 2);
		double q4 = pow(q2, 2);
		double coeffTmp0 = -2.0 * (q2 + 1.0);
		double coeffTmp1 =  3.0 * coeffTmp0;
		double coeffTmp2 = q4 + 4.0*q2 + 1.0;
		double coeffTmp3 =  2.0 * coeffTmp2;
		double coeffTmp4 = -2.0 * (q4 + q2);

		/* interact_grad =  G0innd4JJ + 4*G1innd3JJ + 6*G2innd2JJ + 4*G3innd1JJ + G4innd0JJ +
							coeffTmp0*G0innd3JJ + coeffTmp1*G1innd2JJ + coeffTmp1*G2innd1JJ + coeffTmp0*G3innd0JJ + 
							coeffTmp2*G0innd2JJ + coeffTmp3*G1innd1JJ + coeffTmp2*G2innd0JJ +
							coeffTmp4*G0innd1JJ + coeffTmp4*G1innd0JJ + q4*G0innd0JJ */

		/* ssysparam->interact_grad = G0innd0JJ */
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
                                                                ssysparam->sGJPv->innSMatd0JJ.JA,	
                                                                ssysparam->sGJPv->innSMatd0JJ.val,
                                                                ssysparam->interact_grad.IA,
                                                                ssysparam->interact_grad.JA,
                                                                ssysparam->interact_grad.val,
                                                                ssysparam->sfftv->Gsquare.val,
                                                                nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
                                                                cplxReDofs, 0);
		
		/* G1innd0JJ */
		tCSRmat<double> G1innd0JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
																ssysparam->sGJPv->innSMatd0JJ.JA,	
																ssysparam->sGJPv->innSMatd0JJ.val,
																G1innd0JJ.IA,
																G1innd0JJ.JA,
																G1innd0JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
																cplxReDofs, 1);

		/* ssysparam->interact_grad = coeffTmp4*G1innd0JJ + q4*G0innd0JJ */
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G1innd0JJ.IA, 
														G1innd0JJ.JA, 
														G1innd0JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														coeffTmp4, q4, rhslen);							
		fn_tCSRmat_free_g<double> ( G1innd0JJ );

		/* ssysparam->interact_grad += coeffTmp4*G0innd1JJ */
		tCSRmat<double> G0innd1JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd1JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd1JJ.IA,
																ssysparam->sGJPv->innSMatd1JJ.JA,	
																ssysparam->sGJPv->innSMatd1JJ.val,
																G0innd1JJ.IA,
																G0innd1JJ.JA,
																G0innd1JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd1JJ.nnz,
																cplxReDofs, 0);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G0innd1JJ.IA, 
														G0innd1JJ.JA, 
														G0innd1JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														coeffTmp4, 1.0, rhslen);							
		fn_tCSRmat_free_g<double> ( G0innd1JJ );

		/* ssysparam->interact_grad += coeffTmp2*G2innd0JJ */
		tCSRmat<double> G2innd0JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
																ssysparam->sGJPv->innSMatd0JJ.JA,	
																ssysparam->sGJPv->innSMatd0JJ.val,
																G2innd0JJ.IA,
																G2innd0JJ.JA,
																G2innd0JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
																cplxReDofs, 2);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G2innd0JJ.IA, 
														G2innd0JJ.JA, 
														G2innd0JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														coeffTmp2, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G2innd0JJ );


		/* ssysparam->interact_grad += coeffTmp3*G1innd1JJ */
		tCSRmat<double> G1innd1JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd1JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd1JJ.IA,
																ssysparam->sGJPv->innSMatd1JJ.JA,	
																ssysparam->sGJPv->innSMatd1JJ.val,
																G1innd1JJ.IA,
																G1innd1JJ.JA,
																G1innd1JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd1JJ.nnz,
																cplxReDofs, 1);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G1innd1JJ.IA, 
														G1innd1JJ.JA, 
														G1innd1JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														coeffTmp3, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G1innd1JJ );

		/* ssysparam->interact_grad += coeffTmp2*G0innd2JJ */
		tCSRmat<double> G0innd2JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd2JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd2JJ.IA,
																ssysparam->sGJPv->innSMatd2JJ.JA,	
																ssysparam->sGJPv->innSMatd2JJ.val,
																G0innd2JJ.IA,
																G0innd2JJ.JA,
																G0innd2JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd2JJ.nnz,
																cplxReDofs, 0);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G0innd2JJ.IA, 
														G0innd2JJ.JA, 
														G0innd2JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														coeffTmp2, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G0innd2JJ );


		/* ssysparam->interact_grad += coeffTmp0*G3innd0JJ */
		tCSRmat<double> G3innd0JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
																ssysparam->sGJPv->innSMatd0JJ.JA,	
																ssysparam->sGJPv->innSMatd0JJ.val,
																G3innd0JJ.IA,
																G3innd0JJ.JA,
																G3innd0JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
																cplxReDofs, 3);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G3innd0JJ.IA, 
														G3innd0JJ.JA, 
														G3innd0JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														coeffTmp0, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G3innd0JJ );

		/* ssysparam->interact_grad += coeffTmp1*G2innd1JJ */
		tCSRmat<double> G2innd1JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd1JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd1JJ.IA,
																ssysparam->sGJPv->innSMatd1JJ.JA,	
																ssysparam->sGJPv->innSMatd1JJ.val,
																G2innd1JJ.IA,
																G2innd1JJ.JA,
																G2innd1JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd1JJ.nnz,
																cplxReDofs, 2);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G2innd1JJ.IA, 
														G2innd1JJ.JA, 
														G2innd1JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														coeffTmp1, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G2innd1JJ );

		/* ssysparam->interact_grad += coeffTmp1*G1innd2JJ */
		tCSRmat<double> G1innd2JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd2JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd2JJ.IA,
																ssysparam->sGJPv->innSMatd2JJ.JA,	
																ssysparam->sGJPv->innSMatd2JJ.val,
																G1innd2JJ.IA,
																G1innd2JJ.JA,
																G1innd2JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd2JJ.nnz,
																cplxReDofs, 1);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G1innd2JJ.IA, 
														G1innd2JJ.JA, 
														G1innd2JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														coeffTmp1, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G1innd2JJ );

		/* ssysparam->interact_grad += coeffTmp0*G0innd3JJ */
		tCSRmat<double> G0innd3JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd3JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd3JJ.IA,
																ssysparam->sGJPv->innSMatd3JJ.JA,	
																ssysparam->sGJPv->innSMatd3JJ.val,
																G0innd3JJ.IA,
																G0innd3JJ.JA,
																G0innd3JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd3JJ.nnz,
																cplxReDofs, 0);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G0innd3JJ.IA, 
														G0innd3JJ.JA, 
														G0innd3JJ.val, 
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														coeffTmp0, 1.0, rhslen);							
		fn_tCSRmat_free_g<double> ( G0innd3JJ );

		/* ssysparam->interact_grad += G4innd0JJ */
		tCSRmat<double> G4innd0JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
																ssysparam->sGJPv->innSMatd0JJ.JA,	
																ssysparam->sGJPv->innSMatd0JJ.val,
																G4innd0JJ.IA,
																G4innd0JJ.JA,
																G4innd0JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
																cplxReDofs, 4);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G4innd0JJ.IA, 
														G4innd0JJ.JA, 
														G4innd0JJ.val,
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														1.0, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G4innd0JJ );

		/* ssysparam->interact_grad += 4*G3innd1JJ */
		tCSRmat<double> G3innd1JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd1JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd1JJ.IA,
																ssysparam->sGJPv->innSMatd1JJ.JA,	
																ssysparam->sGJPv->innSMatd1JJ.val,
																G3innd1JJ.IA,
																G3innd1JJ.JA,
																G3innd1JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd1JJ.nnz,
																cplxReDofs, 3);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G3innd1JJ.IA, 
														G3innd1JJ.JA, 
														G3innd1JJ.val,
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														4.0, 1.0, rhslen);							
		fn_tCSRmat_free_g<double> ( G3innd1JJ );

		/* ssysparam->interact_grad += 6*G2innd2JJ */
		tCSRmat<double> G2innd2JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd2JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd2JJ.IA,
																ssysparam->sGJPv->innSMatd2JJ.JA,	
																ssysparam->sGJPv->innSMatd2JJ.val,
																G2innd2JJ.IA,
																G2innd2JJ.JA,
																G2innd2JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd2JJ.nnz,
																cplxReDofs, 2);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G2innd2JJ.IA, 
														G2innd2JJ.JA, 
														G2innd2JJ.val,
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														6.0, 1.0, rhslen);							
		fn_tCSRmat_free_g<double> ( G2innd2JJ );

		/* ssysparam->interact_grad += 4*G1innd3JJ */
		tCSRmat<double> G1innd3JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd3JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd3JJ.IA,
																ssysparam->sGJPv->innSMatd3JJ.JA,	
																ssysparam->sGJPv->innSMatd3JJ.val,
																G1innd3JJ.IA,
																G1innd3JJ.JA,
																G1innd3JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd3JJ.nnz,
																cplxReDofs, 1);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G1innd3JJ.IA, 
														G1innd3JJ.JA, 
														G1innd3JJ.val,
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														4.0, 1.0, rhslen);							
		fn_tCSRmat_free_g<double> ( G1innd3JJ );

		/* ssysparam->interact_grad += G0innd4JJ */
		tCSRmat<double> G0innd4JJ = fn_tCSRmat_init_g<double> (rhslen, rhslen, cplxReDofs*ssysparam->sGJPv->innSMatd4JJ.nnz);
		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_tensor_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd4JJ.IA,
																ssysparam->sGJPv->innSMatd4JJ.JA,	
																ssysparam->sGJPv->innSMatd4JJ.val,
																G0innd4JJ.IA,
																G0innd4JJ.JA,
																G0innd4JJ.val,
																ssysparam->sfftv->Gsquare.val,
																nd, nd, ssysparam->sGJPv->innSMatd4JJ.nnz,
																cplxReDofs, 0);
		numBlocks = (rhslen + blockSize - 1) / blockSize;
		kernel_CSRmat_add <<<numBlocks, blockSize>>> (	G0innd4JJ.IA, 
														G0innd4JJ.JA, 
														G0innd4JJ.val,
														ssysparam->interact_grad.IA,
														ssysparam->interact_grad.JA,
														ssysparam->interact_grad.val,
														1.0, 1.0, rhslen);
		fn_tCSRmat_free_g<double> ( G0innd4JJ );
		
		/* interact_grad =  G0innd4JJ + 4*G1innd3JJ + 6*G2innd2JJ + 4*G3innd1JJ + G4innd0JJ +
							coeffTmp0*G0innd3JJ + coeffTmp1*G1innd2JJ + coeffTmp1*G2innd1JJ + coeffTmp0*G3innd0JJ + 
							coeffTmp2*G0innd2JJ + coeffTmp3*G1innd1JJ + coeffTmp2*G2innd0JJ +
							coeffTmp4*G0innd1JJ + coeffTmp4*G1innd0JJ + q4*G0innd0JJ */
	}
	else
	{
		printf("Error use 'fn_obt_interact_grad'\n");
		printf("'model_type' %s out of consideration.\n", model_type);
	}
}



__global__ void kernel_tensor_diag_CSRmat ( int* s_IA, int* s_JA, double* s_val,
                                            int* l_IA, int* l_JA, double* l_val,
                                            double* Gsquare,
                                            int row, int col, int nnz,
                                            int batchsize, 
											int order) 
{
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < batchsize) {
        for (int i=0; i<nnz; i++)
		{
			l_val[index * nnz + i] = s_val[i] * pow(Gsquare[index], order);
			l_JA[index * nnz + i]  = s_JA[i] + index * col;
		}
		for (int i=1; i<=row; i++)
		{
			l_IA[index* row + i] = s_IA[i] + index * nnz;
		}
    }
}



/**
 * \brief	Get Gsquare from 'ssysparam'; i.e. |R'PBk|^2;
 */
void fn_obt_system_Gsquare ( stu_system_param	*ssysparam )
{
	int cplxReDofs = ssysparam->cplxReDofs;
	int dimRePhy   = ssysparam->dimRePhy;

	/* memory allocation; */
	ssysparam->sfftv->Gsquare = fn_tvec_init_g<double> ( cplxReDofs );
    int blockSize = 256;
    int numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
	kernel_obt_system_Gsquare <<<numBlocks, blockSize>>>(   ssysparam->sfftv->projPlane.val, 
                                                            ssysparam->sfftv->Gsquare.val,
                                                            cplxReDofs,
                                                            dimRePhy );
}


__global__ void kernel_obt_system_Gsquare ( double  *projPlane,
                                            double  *Gsquare,
                                            int     cplxReDofs,
                                            int     dimRePhy )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx < cplxReDofs)
	{
		Gsquare[idx] = 0.0;
        for (int j=0; j<dimRePhy; j++)
		{
			Gsquare[idx] += pow(projPlane[idx*dimRePhy+j], 2);
		}
	}
}


/**
 * \brief	Calculate the integral of 'rhoJCplx' to check whether the system is
 *			mass conservation;
 *
 * 'rhoJCplx':		given variable;
 *
 * 'mass':			the system mass;
 */
double fn_obt_mass			(		stu_system_param			*ssysparam,
									tvec<cufftDoubleComplex>	rhoJCplx,
									cufftDoubleComplex			*mass )
{
	/* parameters; */
	int		nd		= ssysparam->scbndv->nd;
	int		xlen	= ssysparam->scbndv->xlen;
	int cplxReDofs  = ssysparam->scbndv->cplxDofs;

	int blockSize = 256;
    int numBlocks = (nd + blockSize - 1) / blockSize;

	tvec<cufftDoubleComplex> rhoJCplx_firstColumn = fn_tvec_init_g <cufftDoubleComplex> ( nd );
	tvec<cufftDoubleComplex> d0bnd_firstColumn 	  = fn_tvec_init_g <cufftDoubleComplex> ( xlen );
	kernel_obt_firstColumn <<<numBlocks, blockSize>>> ( rhoJCplx.val, rhoJCplx_firstColumn.val, nd, cplxReDofs);
	numBlocks = (xlen + blockSize - 1) / blockSize;
	kernel_obt_firstColumn <<<numBlocks, blockSize>>> ( ssysparam->scbndv->d0bnd.val, d0bnd_firstColumn.val, xlen, cplxReDofs);

	cuDoubleComplex alpha = {1.0, 0.0};
	cuDoubleComplex beta  = {1.0, 0.0};
	/* first column of (Ju + p) */
	checkCudaErrors( cublasZgemm(	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 1, xlen, nd, 
									&alpha, rhoJCplx_firstColumn.val, 1, ssysparam->sGJPv->d0JJ_Z.val, nd, &beta, d0bnd_firstColumn.val, 1) );

	checkCudaErrors( cublasZdotu( 	ssysparam->cuBlasHandle, xlen, d0bnd_firstColumn.val, 1, ssysparam->sGJPv->w_Z.val, 1, mass ));
	
	double alpha1 = 0.5;
	checkCudaErrors( cublasZdscal(	ssysparam->cuBlasHandle, 1, &alpha1, mass, 1) );

	double massAbs = fn_obt_complex_abs ( mass );

	fn_tvec_free_g <cufftDoubleComplex> ( rhoJCplx_firstColumn );
	fn_tvec_free_g <cufftDoubleComplex> ( d0bnd_firstColumn );
	
	return massAbs;
}



__global__ void kernel_obt_firstColumn ( cufftDoubleComplex *mat, cufftDoubleComplex *firstColumn, int row, int col)
{
	int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < row)
	{
		firstColumn[index].x = mat[index * col].x;
		firstColumn[index].y = mat[index * col].y;
	}
}




/**
 * \brief	Mass conservation by using 'fn_obt_mass' and 'fn_main_mass' many
 *			times to reach the desired precision;
 *
 * 'rhoJCplx':		given variable;
 * 'desir_mass':	the desired mass of the system;
 * 'TOL':			the maximal allowable tollerance;
 *
 * 'rhoJCplxMass':	return variable whose mass reaches 'desir_mass';
 * 'mass':			return the system mass;
 */
double fn_reach_mass	(	stu_system_param			*ssysparam,
							tvec<cufftDoubleComplex>	rhoJCplx,
							cufftDoubleComplex			*mass,
							double						desir_mass,
							double						TOL	)
{
	double massAbs;
	massAbs = fn_obt_mass ( ssysparam, rhoJCplx, mass );
	double err = massAbs - desir_mass;

	while ( fabs(err) > TOL )
	{
		kernel_mass_add_desir <<<1,1>>> (mass, desir_mass);
		fn_maintain_mass ( ssysparam, rhoJCplx, mass );
		massAbs = fn_obt_mass ( ssysparam, rhoJCplx, mass );
		err = massAbs - desir_mass;
	}
	return massAbs;
}


__global__ void kernel_mass_add_desir (cufftDoubleComplex* src, double constant )
{
	int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index == 0)
	{
		src[0].x += constant;
	}
}


/**
 * \brief	Maintain the system mass;
 *
 * 'rhoJCplx':		given variable;
 * 'mass':			the system mass;
 *
 * 'rhoJCplxMass':	return variable;
 */
void fn_maintain_mass		(	stu_system_param			*ssysparam,
								tvec<cufftDoubleComplex>	rhoJCplx,
								cufftDoubleComplex			*mass	)
{
	/* parameters; */
	int		nd		= ssysparam->scbndv->nd;
	int		xlen	= ssysparam->scbndv->xlen;
	int cplxReDofs  = ssysparam->scbndv->cplxDofs;

	int blockSize = 256;
    int numBlocks = (nd + blockSize - 1) / blockSize;

	tvec<cufftDoubleComplex> rhoJCplx_firstColumn = fn_tvec_init_g<cufftDoubleComplex> ( nd );
	tvec<cufftDoubleComplex> rhoCplx 	  		  = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
	kernel_obt_firstColumn <<<numBlocks, blockSize>>> ( rhoJCplx.val, rhoJCplx_firstColumn.val, nd, cplxReDofs);

	cuDoubleComplex alpha = {1.0, 0.0};
	cuDoubleComplex beta  = {0.0, 0.0};
	/* first column of (Ju) */
	checkCudaErrors( cublasZgemm(	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 1, xlen, nd, 
								&alpha, rhoJCplx_firstColumn.val, 1, ssysparam->sGJPv->d0JJ_Z.val, nd, &beta, rhoCplx.val, 1) );

	tvec<cufftDoubleComplex> massTmp  = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
	cufftDoubleComplex mass_h;
	checkCudaErrors( cudaMemcpy( &mass_h, mass, 1 * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost) );
	fn_Ztvec_setValue ( massTmp, mass_h.x, mass_h.y );


	/* Ju - mass */
	alpha.x = -1.0;
	checkCudaErrors( cublasZaxpy( ssysparam->cuBlasHandle, xlen, &alpha, massTmp.val, 1, rhoCplx.val, 1) );


	/* rhs = J'w (Ju-mass) */
	alpha.x = 1.0;
	tvec<cufftDoubleComplex> rhs = fn_tvec_init_g <cufftDoubleComplex> (nd);
	checkCudaErrors( cublasZgemm(	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, nd, 1, xlen, 
									&alpha, ssysparam->sGJPv->d0JJw_Z.val, nd, rhoCplx.val, xlen,  &beta, rhs.val, nd) );

	
	/* [J,J]u = [J, Ju-mass]*/
	tvec<cufftDoubleComplex> rslt 			= fn_tvec_init_g <cufftDoubleComplex> (nd);
	tvec<cufftDoubleComplex> innSMatd0JJ_Z 	= fn_tvec_init_g <cufftDoubleComplex> (ssysparam->sGJPv->innSMatd0JJ.nnz);
	numBlocks = (ssysparam->sGJPv->innSMatd0JJ.nnz + blockSize - 1) / blockSize;
	kernel_tvec_D2Z <<<numBlocks, blockSize>>> ( ssysparam->sGJPv->innSMatd0JJ.val, innSMatd0JJ_Z.val, ssysparam->sGJPv->innSMatd0JJ.nnz );

	cusparseMatDescr_t descrA;
	checkCudaErrors( cusparseCreateMatDescr(&descrA) );
	checkCudaErrors( cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_GENERAL) );
	checkCudaErrors( cusparseSetMatIndexBase(descrA, CUSPARSE_INDEX_BASE_ZERO) );

	int singularity;
	cusolverSpZcsrlsvchol(	ssysparam->cuSolverHandle, 
							nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
							descrA, 
							innSMatd0JJ_Z.val, 
							ssysparam->sGJPv->innSMatd0JJ.IA, 
							ssysparam->sGJPv->innSMatd0JJ.JA, 
							rhs.val,
							1e-6, 
							0, 
							rslt.val, 
							&singularity );

	numBlocks = (nd + blockSize - 1) / blockSize;
	kernel_tvec2MatFirstColumn <<<numBlocks, blockSize>>> ( rhoJCplx.val, rslt.val, nd, cplxReDofs );

	fn_tvec_free_g<cufftDoubleComplex> ( rhoJCplx_firstColumn );
	fn_tvec_free_g<cufftDoubleComplex> ( rhoCplx );
	fn_tvec_free_g<cufftDoubleComplex> ( massTmp );
	fn_tvec_free_g<cufftDoubleComplex> ( rhs );
	fn_tvec_free_g<cufftDoubleComplex> ( rslt );
	fn_tvec_free_g<cufftDoubleComplex> ( innSMatd0JJ_Z );
	checkCudaErrors( cusparseDestroyMatDescr(descrA) );
}


__global__ void kernel_tvec2MatFirstColumn ( 	cufftDoubleComplex *mat, 
												cufftDoubleComplex *firstColum, 
												int row, 
												int col )
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if ( tid < row )
	{
		mat[tid * col].x = firstColum[tid].x;
		mat[tid * col].y = firstColum[tid].y;
	}
}


/* 
*
*/
void fn_calc_system_energy (  	stu_system_param 			*ssysparam,
								tvec<cufftDoubleComplex>	rhoJCplx,
								tvec<double> 				energy,
								bool 						withGrad )
{
	/* dense Matrix: rhoCplx = d0JJ * rhoJCplx + d0bnd */
	int		nd		= ssysparam->scbndv->nd;
	int		xlen	= ssysparam->scbndv->xlen;
	int cplxReDofs  = ssysparam->cplxReDofs;
	int bndLen		= xlen*cplxReDofs;
	cuDoubleComplex alpha2 = {1.0, 0.0};
	cuDoubleComplex beta2  = {1.0, 0.0};
	int blockSize = 256;
    int numBlocks = (cplxReDofs + blockSize - 1) / blockSize;

	tvec<cufftDoubleComplex> rhoPotenCplx = fn_tvec_init_g <cufftDoubleComplex> ( bndLen );

	/* rhoCplx = d0JJ * rhoJCplx + d0bnd */
	checkCudaErrors( cudaMemcpy( ssysparam->sfftv->rhoCplx.val, ssysparam->scbndv->d0bnd.val, sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );
	checkCudaErrors( cublasZgemm( ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxReDofs, xlen, nd, 
								&alpha2, rhoJCplx.val, cplxReDofs, ssysparam->sGJPv->d0JJ_Z.val, nd, 
								&beta2,  ssysparam->sfftv->rhoCplx.val, cplxReDofs) );
	
	/* rhod2Cplx = d2JJ * rhoJCplx + d2bnd */
	tvec<cufftDoubleComplex> rhod2Cplx = fn_tvec_init_g<cufftDoubleComplex> ( bndLen );
	checkCudaErrors( cudaMemcpy(	rhod2Cplx.val, ssysparam->scbndv->d2bnd.val, sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );
	checkCudaErrors( cublasZgemm(	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxReDofs, xlen, nd, 
									&alpha2, rhoJCplx.val, cplxReDofs, ssysparam->sGJPv->d2JJ_Z.val, nd, 
									&beta2, rhod2Cplx.val, cplxReDofs) );
	
	/** 
	 * project to Fourier space;
	 *					rhoCplx = rhoJCplx * d0JJ + d0bnd;
	 * \partial_{x}^{2} rhoCplx = rhoJCplx * d2JJ + d2bnd;
	 * \partial_{x}^{4} rhoCplx = rhoJCplx * d4JJ + d4bnd;
	 * \partial_{x}^{6} rhoCplx = rhoJCplx * d6JJ + d6bnd;
	 *
	 * calculate free energies and entropy gradient;
	 */
	if ( strcmp(model_type, "LB") == 0 )
	{
		/* One_Gsquare = -1.0*k^2 + 1 */
		tvec<double> One_Gsquare = fn_tvec_init_g <double> ( cplxReDofs );
		fn_Dtvec_setValue ( One_Gsquare, 1.0 );
		double alpha1 = -1.0;
		checkCudaErrors( cublasDaxpy(	ssysparam->cuBlasHandle, cplxReDofs, 
										&alpha1, ssysparam->sfftv->Gsquare.val, 1, One_Gsquare.val, 1) );

		/* double to complex */
		tvec<cufftDoubleComplex> One_Gsquare_Z = fn_tvec_init_g <cufftDoubleComplex> ( cplxReDofs );
		fn_tvec_D2Z ( One_Gsquare, One_Gsquare_Z );

		/* rhoPotenCplx = rhod2Cplx + (1-k2)*rhod0Cplx; */
		checkCudaErrors( cublasZdgmm(	ssysparam->cuBlasHandle, CUBLAS_SIDE_LEFT, cplxReDofs, xlen, 
										ssysparam->sfftv->rhoCplx.val, cplxReDofs, One_Gsquare_Z.val, 1, rhoPotenCplx.val, cplxReDofs) );
		checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, bndLen, &alpha2, rhod2Cplx.val, 1, rhoPotenCplx.val, 1) );
		
		fn_tvec_free_g <double>	( One_Gsquare );
		fn_tvec_free_g<cufftDoubleComplex> ( One_Gsquare_Z );
	}
	else if ( strcmp(model_type, "LP") == 0 )
	{
		/* rhod4Cplx = d4JJ * rhoJCplx + d4bnd */
		tvec<cufftDoubleComplex> rhod4Cplx = fn_tvec_init_g<cufftDoubleComplex> ( bndLen );
		checkCudaErrors( cudaMemcpy(	rhod4Cplx.val, ssysparam->scbndv->d4bnd.val, sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );
		checkCudaErrors( cublasZgemm(	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxReDofs, xlen, nd, 
										&alpha2, rhoJCplx.val, cplxReDofs, ssysparam->sGJPv->d4JJ_Z.val, nd, 
										&beta2, rhod4Cplx.val, cplxReDofs) );

		double q = ssysparam->scale_val_c[1];
		double q2 = pow(q, 2);
		double coeffTmp = 1.0 + q2;
		tvec<cufftDoubleComplex> coeff0 	= fn_tvec_init_g <cufftDoubleComplex> ( cplxReDofs );
		tvec<cufftDoubleComplex> coeff2 	= fn_tvec_init_g <cufftDoubleComplex> ( cplxReDofs );
		tvec<cufftDoubleComplex> tmp 		= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );

		numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
		kernel_obt_rhoPotenCplx_coeff <<<numBlocks, blockSize>>> ( coeff0.val, coeff2.val, 
																	ssysparam->sfftv->Gsquare.val, 
																	q2, coeffTmp, cplxReDofs);

		checkCudaErrors( cudaMemcpy(	rhoPotenCplx.val, rhod4Cplx.val, sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );

		checkCudaErrors( cublasZdgmm(	ssysparam->cuBlasHandle, CUBLAS_SIDE_LEFT, cplxReDofs, xlen, 
										rhod2Cplx.val, cplxReDofs, coeff2.val, 1, tmp.val, cplxReDofs) );
		checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, bndLen, &alpha2, tmp.val, 1, rhoPotenCplx.val, 1) );

		checkCudaErrors( cublasZdgmm(	ssysparam->cuBlasHandle, CUBLAS_SIDE_LEFT, cplxReDofs, xlen, 
										ssysparam->sfftv->rhoCplx.val, cplxReDofs, coeff0.val, 1, tmp.val, cplxReDofs) );
		checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, bndLen, &alpha2, tmp.val, 1, rhoPotenCplx.val, 1) );

		fn_tvec_free_g<cufftDoubleComplex> ( coeff0 );
		fn_tvec_free_g<cufftDoubleComplex> ( coeff2 );
		fn_tvec_free_g<cufftDoubleComplex> ( rhod4Cplx );
		fn_tvec_free_g<cufftDoubleComplex> ( tmp );
	}
	else
	{
		printf("Error use 'fn_calc_system_energy'\n");
		printf("'model_type' %s out of consideration.\n", model_type);
	}
	
	/* calculation convolution */
	tvec<cufftDoubleComplex> rhoPotenCplxQuad = fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
	fn_convolution ( rhoPotenCplx, rhoPotenCplxQuad, ssysparam->sfftv, 2 );
	fn_convolution ( ssysparam->sfftv->rhoCplx, ssysparam->sfftv->quadTerm, ssysparam->sfftv, 2 );
	fn_convolution ( ssysparam->sfftv->rhoCplx, ssysparam->sfftv->cubTerm,  ssysparam->sfftv, 3 );
	fn_convolution ( ssysparam->sfftv->rhoCplx, ssysparam->sfftv->quarTerm, ssysparam->sfftv, 4 );


	/* calculation energy of system */
	double energy_1;
	double energy_2, energy_3, energy_4;
	tvec<double> rhoPotenCplxQuad_firstColumn 	= fn_tvec_init_g <double> ( xlen );
	tvec<double> quadTerm_firstColumn 			= fn_tvec_init_g <double> ( xlen );
	tvec<double> cubTerm_firstColumn  			= fn_tvec_init_g <double> ( xlen );
	tvec<double> quarTerm_firstColumn 			= fn_tvec_init_g <double> ( xlen );
	// Convert the first column of the complex matrix to double
	numBlocks = (xlen + blockSize - 1) / blockSize;
    kernel_obt_firstColumn_D <<<numBlocks, blockSize>>> ( rhoPotenCplxQuad.val, 			rhoPotenCplxQuad_firstColumn.val, xlen, cplxReDofs);
	kernel_obt_firstColumn_D <<<numBlocks, blockSize>>> ( ssysparam->sfftv->quadTerm.val, 	quadTerm_firstColumn.val,	xlen, cplxReDofs);
	kernel_obt_firstColumn_D <<<numBlocks, blockSize>>> ( ssysparam->sfftv->cubTerm.val, 	cubTerm_firstColumn.val, 	xlen, cplxReDofs);
	kernel_obt_firstColumn_D <<<numBlocks, blockSize>>> ( ssysparam->sfftv->quarTerm.val, 	quarTerm_firstColumn.val, 	xlen, cplxReDofs);
    
	checkCudaErrors( cublasDdot( ssysparam->cuBlasHandle, xlen, rhoPotenCplxQuad_firstColumn.val, 1, ssysparam->sGJPv->w.val, 1, &energy_1 ));
	checkCudaErrors( cublasDdot( ssysparam->cuBlasHandle, xlen, quadTerm_firstColumn.val, 1, ssysparam->sGJPv->w.val, 1, &energy_2));
	checkCudaErrors( cublasDdot( ssysparam->cuBlasHandle, xlen, cubTerm_firstColumn.val,  1, ssysparam->sGJPv->w.val, 1, &energy_3 ));
	checkCudaErrors( cublasDdot( ssysparam->cuBlasHandle, xlen, quarTerm_firstColumn.val, 1, ssysparam->sGJPv->w.val, 1, &energy_4 ));
	
	energy_1 *= 0.5*0.5*ssysparam->model_xi;
	energy_2 = (-ssysparam->model_tau/2.0*energy_2 - ssysparam->model_gamma/3.0*energy_3 + ssysparam->model_kappa/4.0*energy_4) * 0.5;
	kernel_obt_sys_energy <<<1,1>>> ( energy.val, energy_1, energy_2 );

	if ( withGrad )
	{
		double model_tau   = -ssysparam->model_tau;
		double model_gamma = -ssysparam->model_gamma;
		double model_kappa = ssysparam->model_kappa;
		tvec<cufftDoubleComplex> ConstMultrhoCplx 	= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
		tvec<cufftDoubleComplex> ConstMultquadTerm 	= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
		checkCudaErrors( cudaMemcpy(ConstMultrhoCplx.val, ssysparam->sfftv->rhoCplx.val, 
					sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );
		checkCudaErrors( cudaMemcpy(ConstMultquadTerm.val, ssysparam->sfftv->quadTerm.val, 
					sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );
		checkCudaErrors( cudaMemcpy(ssysparam->sfftv->gradient.val, ssysparam->sfftv->cubTerm.val, 
					sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );

		checkCudaErrors( cublasZdscal(ssysparam->cuBlasHandle, bndLen, &model_tau, 		ConstMultrhoCplx.val, 1) );
		checkCudaErrors( cublasZdscal(ssysparam->cuBlasHandle, bndLen, &model_gamma, 	ConstMultquadTerm.val, 1) );
		checkCudaErrors( cublasZdscal(ssysparam->cuBlasHandle, bndLen, &model_kappa, 	ssysparam->sfftv->gradient.val, 1) );

		checkCudaErrors( cublasZaxpy(ssysparam->cuBlasHandle, bndLen, 
							&alpha2, ConstMultrhoCplx.val, 1, ConstMultquadTerm.val, 1) );
		checkCudaErrors( cublasZaxpy(ssysparam->cuBlasHandle, bndLen, 
							&alpha2, ConstMultquadTerm.val, 1, ssysparam->sfftv->gradient.val, 1) );

		fn_tvec_free_g <cufftDoubleComplex> (ConstMultrhoCplx);
		fn_tvec_free_g <cufftDoubleComplex> (ConstMultquadTerm);	
	}

	/* free memory */
	fn_tvec_free_g<cufftDoubleComplex> ( rhoPotenCplxQuad );
	fn_tvec_free_g<cufftDoubleComplex> ( rhoPotenCplx );
	fn_tvec_free_g<cufftDoubleComplex> ( rhod2Cplx );
	
	fn_tvec_free_g <double>	( rhoPotenCplxQuad_firstColumn );
	fn_tvec_free_g <double>	( quadTerm_firstColumn );
	fn_tvec_free_g <double>	( cubTerm_firstColumn );
	fn_tvec_free_g <double>	( quarTerm_firstColumn );
}



__global__ void kernel_obt_rhoPotenCplx_coeff ( cufftDoubleComplex *coeff0, 
												cufftDoubleComplex *coeff2, 
												double 				*Gsquare, 
												double 				q2, 
												double 				coeffTmp, 
												int 				cplxReDofs )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < cplxReDofs)
	{
        coeff0[idx].x = q2 - coeffTmp*Gsquare[idx] + pow(Gsquare[idx], 2);
		coeff0[idx].y = 0.0;

        coeff2[idx].x = coeffTmp - 2.0*Gsquare[idx];
		coeff2[idx].y = 0.0;
    }

}


__global__ void kernel_obt_firstColumn_D ( cufftDoubleComplex *src, 
										 double 			*rslt, 
										 int 				rows, 
										 int 				cols )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < rows) {
        rslt[idx] = src[idx * cols].x;
    }
}


__global__ void kernel_obt_sys_energy ( double *energy,
										double energy_1,
										double energy_2 )
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if ( tid == 0 )
	{
		energy[0] = energy_1;
		energy[1] = energy_2;
		energy[2] = energy_1 + energy_2;
	}
}


void fn_obt_iter_rhs (stu_system_param		   *ssysparam )
{
	int		nd		 = ssysparam->sGJPv->nd;
	int		xlen	 = ssysparam->sGJPv->xlen;
	int	cplxReDofs	 = ssysparam->cplxReDofs;
	int		rhsLen	 = nd 	* cplxReDofs;
	int		bndLen	 = xlen * cplxReDofs;
	double model_xi  = ssysparam->model_xi;

	cufftDoubleComplex model_xi_Z = {0.0, 0.0};
	model_xi_Z.x = model_xi;

	tvec<cufftDoubleComplex> rhoTmp1 = fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
	tvec<cufftDoubleComplex> rhoTmp2 = fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
	cufftDoubleComplex alpha = {1.0, 0.0};
	cufftDoubleComplex beta  = {0.0, 0.0};
	checkCudaErrors( cublasZgemm(  	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxReDofs, xlen, nd, 
									&alpha, ssysparam->scbndv->rhoJCplx.val, cplxReDofs, 
											ssysparam->sGJPv->d0JJ_Z.val, nd, &beta, rhoTmp1.val, cplxReDofs) );
	checkCudaErrors( cudaMemcpy(rhoTmp2.val, ssysparam->sfftv->gradient.val, 
					sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );
	checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, bndLen, &model_xi_Z, ssysparam->interact_bnd_grad.val, 1, rhoTmp2.val, 1) );

	/* J.' * diag(w) */
	tvec<cufftDoubleComplex> iter_rho_rhs_trans 	= fn_tvec_init_g <cufftDoubleComplex> (rhsLen);
	tvec<cufftDoubleComplex> iter_entropy_rhs_trans = fn_tvec_init_g <cufftDoubleComplex> (rhsLen);
	checkCudaErrors( cublasZgemm(	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_T, cplxReDofs, nd, xlen,
									&alpha, rhoTmp1.val, cplxReDofs, ssysparam->sGJPv->d0JJw_Z.val, nd, 
									&beta, iter_rho_rhs_trans.val, cplxReDofs) );
	checkCudaErrors( cublasZgemm(	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_T, cplxReDofs, nd, xlen,
									&alpha, rhoTmp2.val, cplxReDofs, ssysparam->sGJPv->d0JJw_Z.val, nd, 
									&beta, iter_entropy_rhs_trans.val, cplxReDofs) );

	checkCudaErrors( cublasZgeam(	ssysparam->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, nd, cplxReDofs,
									&alpha, iter_rho_rhs_trans.val, cplxReDofs, 
									&beta, iter_rho_rhs_trans.val, nd, ssysparam->iter_rho_rhs.val, nd) );
	checkCudaErrors( cublasZgeam(	ssysparam->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, nd, cplxReDofs,
									&alpha, iter_entropy_rhs_trans.val, cplxReDofs, 
									&beta, iter_entropy_rhs_trans.val, nd, ssysparam->iter_entropy_rhs.val, nd) );
	

	fn_tvec_free_g <cufftDoubleComplex> (rhoTmp1);
	fn_tvec_free_g <cufftDoubleComplex> (rhoTmp2);
	fn_tvec_free_g <cufftDoubleComplex> (iter_rho_rhs_trans);
	fn_tvec_free_g <cufftDoubleComplex> (iter_entropy_rhs_trans);
}



void fn_obt_iter_rhs_bdf (stu_system_param		   *ssysparam )
{
	int		nd		 = ssysparam->sGJPv->nd;
	int		xlen	 = ssysparam->sGJPv->xlen;
	int	cplxReDofs	 = ssysparam->cplxReDofs;
	int		rhsLen	 = nd 	* cplxReDofs;
	int		bndLen	 = xlen * cplxReDofs;
	double model_xi  = ssysparam->model_xi;

	cufftDoubleComplex model_xi_Z = {0.0, 0.0};
	model_xi_Z.x = model_xi;

	tvec<cufftDoubleComplex> rhoJCplxDiff = fn_tvec_init_g <cufftDoubleComplex> ( rhsLen );
	tvec<cufftDoubleComplex> rhoTmp1 	  = fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
	tvec<cufftDoubleComplex> rhoTmp2 	  = fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
	
	
	int blockSize = 256;
    int numBlocks = (rhsLen + blockSize - 1) / blockSize;
	kernel_Ztvec_add <<<numBlocks, blockSize>>> (rhoJCplxDiff.val, ssysparam->scbndv->rhoJCplx.val, ssysparam->scbndv->rhoJCplxOld.val, rhsLen, 4.0/3.0, -1.0/3.0);

	cufftDoubleComplex alpha = {1.0, 0.0};
	cufftDoubleComplex beta  = {0.0, 0.0};
	checkCudaErrors( cublasZgemm(  	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxReDofs, xlen, nd, 
									&alpha, rhoJCplxDiff.val, cplxReDofs, 
											ssysparam->sGJPv->d0JJ_Z.val, nd, &beta, rhoTmp1.val, cplxReDofs) );

	checkCudaErrors( cudaMemcpy(rhoTmp2.val, ssysparam->sfftv->gradient.val, 
					sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );
	checkCudaErrors( cublasZaxpy(	ssysparam->cuBlasHandle, bndLen, &model_xi_Z, ssysparam->interact_bnd_grad.val, 1, rhoTmp2.val, 1) );

	/* J.' * diag(w) */
	tvec<cufftDoubleComplex> iter_rho_rhs_trans 	= fn_tvec_init_g <cufftDoubleComplex> (rhsLen);
	tvec<cufftDoubleComplex> iter_entropy_rhs_trans = fn_tvec_init_g <cufftDoubleComplex> (rhsLen);
	checkCudaErrors( cublasZgemm(	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_T, cplxReDofs, nd, xlen,
									&alpha, rhoTmp1.val, cplxReDofs, ssysparam->sGJPv->d0JJw_Z.val, nd, 
									&beta, iter_rho_rhs_trans.val, cplxReDofs) );
	checkCudaErrors( cublasZgemm(	ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_T, cplxReDofs, nd, xlen,
									&alpha, rhoTmp2.val, cplxReDofs, ssysparam->sGJPv->d0JJw_Z.val, nd, 
									&beta, iter_entropy_rhs_trans.val, cplxReDofs) );

	checkCudaErrors( cublasZgeam(	ssysparam->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, nd, cplxReDofs,
									&alpha, iter_rho_rhs_trans.val, cplxReDofs, 
									&beta, iter_rho_rhs_trans.val, nd, ssysparam->iter_rho_rhs.val, nd) );
	checkCudaErrors( cublasZgeam(	ssysparam->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, nd, cplxReDofs,
									&alpha, iter_entropy_rhs_trans.val, cplxReDofs, 
									&beta, iter_entropy_rhs_trans.val, nd, ssysparam->iter_entropy_rhs.val, nd) );
	
	fn_tvec_free_g <cufftDoubleComplex> (rhoJCplxDiff);
	fn_tvec_free_g <cufftDoubleComplex> (rhoTmp1);
	fn_tvec_free_g <cufftDoubleComplex> (rhoTmp2);
	fn_tvec_free_g <cufftDoubleComplex> (iter_rho_rhs_trans);
	fn_tvec_free_g <cufftDoubleComplex> (iter_entropy_rhs_trans);
}


/**
 * \brief	Calculate the rhoJCplx weighted difference between two adjacent steps;
 *
 * \return	rhoJCplxDiff = (rhoJCplxNew - rhoJCplx) * d0JJ * w;
 *			rhoJCplxDiff: a 'tvec' vector with 'cplxReDofs' elements;
 */
void fn_diff_weight_rhoJCplx	(	stu_system_param				*ssysparam,
									tvec<cufftDoubleComplex>		rhoJCplxNew,
									tvec<cufftDoubleComplex>		rhoJCplx,
									tvec<cufftDoubleComplex>		rhoJCplxDiff )
{
	/* parameters; */
	int		  nd = ssysparam->scbndv->nd;
	int		xlen = ssysparam->scbndv->xlen;
	int cplxDofs = ssysparam->scbndv->cplxDofs;
	int   rhoLen = nd*cplxDofs;

	tvec<cufftDoubleComplex> wd0JJ 		 	 = fn_tvec_init_g <cufftDoubleComplex> (nd);
	tvec<cufftDoubleComplex> rhoJCplxDiffTmp = fn_tvec_init_g <cufftDoubleComplex> (rhoLen);
	
	cuDoubleComplex alpha = {1.0, 0.0};
	cuDoubleComplex beta  = {0.0, 0.0};
	checkCudaErrors( cublasZgemm(   ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, nd, 1, xlen, 
								    &alpha, ssysparam->sGJPv->d0JJ_Z.val, nd, ssysparam->sGJPv->w_Z.val, xlen, 
								    &beta, wd0JJ.val, nd) );
	/* rhoJCplxDiffTmp = rhoJCplxNew - rhoJCplx */
	checkCudaErrors( cudaMemcpy( rhoJCplxDiffTmp.val, rhoJCplxNew.val, sizeof(cufftDoubleComplex)*rhoLen, cudaMemcpyDeviceToDevice) );
	alpha.x = -1.0;
	checkCudaErrors( cublasZaxpy(   ssysparam->cuBlasHandle, rhoLen, &alpha, rhoJCplx.val, 1, rhoJCplxDiffTmp.val, 1) );

	/* rhoJCplxDiff = wd0JJ * rhoJCplxDiffTmp */
	alpha.x = 1.0;
	checkCudaErrors( cublasZgemm(   ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_T, 1, cplxDofs, nd, 
								    &alpha, wd0JJ.val, 1, rhoJCplxDiffTmp.val, cplxDofs, 
								    &beta, rhoJCplxDiff.val, 1) );

	fn_tvec_free_g <cufftDoubleComplex> (wd0JJ);
	fn_tvec_free_g <cufftDoubleComplex> (rhoJCplxDiffTmp);
}


/**
 * \brief	Calculate the gradient weighted difference between two adjacent steps;
 *
 * \return	gradientW = (gradient - gradientOld) * w;
 *			gradientW: a 'tvec' vector with 'cplxReDofs' elements;
 */
void fn_diff_weight_gradient	(	stu_system_param				*ssysparam,
									tvec<cufftDoubleComplex>		gradientNew,
									tvec<cufftDoubleComplex>		gradient,
									tvec<cufftDoubleComplex>		gradientDiff )
{
	/* parameters; */
	int		nd		= ssysparam->scbndv->nd;
	int		xlen	= ssysparam->scbndv->xlen;
	int  cplxDofs   = ssysparam->scbndv->cplxDofs;
	int	  bndLen 	= xlen*cplxDofs;

	tvec<cufftDoubleComplex> gradientDiffTmp = fn_tvec_init_g <cufftDoubleComplex> (bndLen);
	/* gradientDiffTmp = gradientNew - gradient */
	cuDoubleComplex alpha = {1.0, 0.0};
	cuDoubleComplex beta  = {0.0, 0.0};
	checkCudaErrors( cudaMemcpy( gradientDiffTmp.val, gradientNew.val, sizeof(cufftDoubleComplex)*bndLen, cudaMemcpyDeviceToDevice) );
	alpha.x = -1.0;
	checkCudaErrors( cublasZaxpy(   ssysparam->cuBlasHandle, bndLen, &alpha, gradient.val, 1, gradientDiffTmp.val, 1) );

	/* gradienDiff = w * gradienDiffTmp */
	alpha.x = 1.0;
	checkCudaErrors( cublasZgemm(   ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_T, 1, cplxDofs, xlen, 
								    &alpha, ssysparam->sGJPv->w_Z.val, 1, gradientDiffTmp.val, cplxDofs, 
								    &beta, gradientDiff.val, 1) );

	fn_tvec_free_g<cufftDoubleComplex> (gradientDiffTmp);

}







/* solve Aj*xj = bj, bj=batchsize*nd */
void fn_cusolverSpZcsrlsvcholsvBatched ( tvec<cufftDoubleComplex>	iter_matrix_Z,
										tCSRmat<double>	iter_matrix,
										tvec<cufftDoubleComplex>	iter_rhs, 
										tvec<cufftDoubleComplex>	rhoJCplxNew,
										cusparseMatDescr_t 			descrA,
										cusolverSpHandle_t 		   cuSolverHandle,
										int							nd,
										int							cplxReDofs,
										int							diag_nnz )
{
	int batchsize = cplxReDofs/24;
	int solve_num = (cplxReDofs-1)/batchsize + 1;
	int last_batchsize = cplxReDofs-(solve_num-1)*batchsize;

	int rhsLen		= batchsize*nd;
	int nnz 		= batchsize*diag_nnz;

	int singularity;
	for (int i=0; i<solve_num; i++)
	{	
		if (i == solve_num-1)
		{
			rhsLen	= last_batchsize*nd;
			nnz 	= last_batchsize*diag_nnz;
		}
		
		checkCudaErrors( cusolverSpZcsrlsvchol( cuSolverHandle, 
												rhsLen, nnz, 
												descrA, 
												iter_matrix_Z.val + i*batchsize*diag_nnz, iter_matrix.IA, iter_matrix.JA, 
												iter_rhs.val + i*batchsize*nd,
												1e-6,  
												0,
												rhoJCplxNew.val + i*batchsize*nd, 
												&singularity) );
	}
}
