/*! \file	SysInitVal.cu
 *
 * \brief	Construct the initial value of interface system
 *			by connecting two bulk phases;
 *
 */

#include "Data.h"
#include "Head.h"
#include "DataOperators.h"
#include "Mytimer.h"
#include "Functs.h"


/**
 * \brief	Initialization and preparation;
 *			Connect two bulk phases to construct the system initial value;	
 *
 * \param	sbulkparam:		the structure body for bulk phases;
 * \param	ssysparam:		the structure body for the interface system;
 *
 */
void fn_system_initial_value (	stu_bulk_param			*sbulkparam1,
								stu_bulk_param			*sbulkparam2,
								stu_system_param		*ssysparam )
{
	printf(" <========== Generate the system initial value ==========> \n\n");
	checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

	/* memory allocation for 'scbndv'; */
	fn_common_memory_alloc (sbulkparam1->sbndv, ssysparam->scbndv, 
							ssysparam->cplxReDofs, "part");

	/* construct initial value of the interface system; */
	fn_connect_init_value ( sbulkparam1, sbulkparam2, ssysparam );

	/* connect boundary polynomials of the left/right bulk phases; */
	fn_connect_rebnd ( sbulkparam1->srebndv, sbulkparam2->srebndv, ssysparam );

	/* save */
	if (ssysparam->isSave)
	{
		fn_Ztvec_save (ssysparam->scbndv->d0bnd, "sys_d0bnd.dat");
		fn_Ztvec_save (ssysparam->scbndv->d2bnd, "sys_d2bnd.dat");
	}

	/* release memory about 'srebndv'; */
	fn_total_bulk_memory_free ( sbulkparam1 );
	fn_total_bulk_memory_free ( sbulkparam2 );

	checkCudaErrors( cudaDeviceSynchronize() );
	timer.pause();
	printf("\t ***** time cost of generation of system initial value: ");
	printf("%f seconds *****\n\n", timer.get_current_time());
}


/**
 * \brief	connect the polynomials (left/right) by the smooth function;
 */
void fn_connect_rebnd  (	stu_bnd_var			    *srebndv1,
							stu_bnd_var			    *srebndv2,
							stu_system_param	    *ssysparam )
{
	/* load parameters; */
	int nd			= ssysparam->scbndv->nd; 
	int xlen		= ssysparam->scbndv->xlen;
	int cplxReDofs	= ssysparam->cplxReDofs;
	int dimRePhy	= ssysparam->dimRePhy;
	int dimReCpt	= ssysparam->dimReCpt;
	double smooth	= ssysparam->smooth;
	double initDist1 = ssysparam->initDist1;	// the end position of left bulk phase;
	double initDist2 = ssysparam->initDist2;	// the end position of right bulk phase;

	/* temporary variables for the smooth function; */
	tvec<cufftDoubleComplex> d0maskL = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
	tvec<cufftDoubleComplex> d0maskR = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
	tvec<cufftDoubleComplex> d1maskL = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
	tvec<cufftDoubleComplex> d1maskR = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
	tvec<cufftDoubleComplex> d2maskL = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
	tvec<cufftDoubleComplex> d2maskR = fn_tvec_init_g<cufftDoubleComplex> ( xlen );

	int blockSize = 256;
    int numBlocks = (xlen + blockSize - 1) / blockSize;
	kernel_obt_connect_func_d0 <<<numBlocks,  blockSize>>> (d0maskL.val, ssysparam->sGJPv->x.val, smooth, initDist1, 1, xlen );
	kernel_obt_connect_func_d0 <<<numBlocks,  blockSize>>> (d0maskR.val, ssysparam->sGJPv->x.val, smooth, initDist2, 2, xlen );
	kernel_obt_connect_func_d1 <<<numBlocks,  blockSize>>> (d1maskL.val, ssysparam->sGJPv->x.val, smooth, initDist1, 1, xlen );
	kernel_obt_connect_func_d1 <<<numBlocks,  blockSize>>> (d1maskR.val, ssysparam->sGJPv->x.val, smooth, initDist2, 2, xlen );
	kernel_obt_connect_func_d2 <<<numBlocks,  blockSize>>> (d2maskL.val, ssysparam->sGJPv->x.val, smooth, initDist1, 1, xlen );
	kernel_obt_connect_func_d2 <<<numBlocks,  blockSize>>> (d2maskR.val, ssysparam->sGJPv->x.val, smooth, initDist2, 2, xlen );

	tvec<cufftDoubleComplex> tmp1 = fn_tvec_init_g<cufftDoubleComplex> ( xlen * cplxReDofs );
	/* sys_d0bnd = d0maskL*bulk1_d0bnd + d0maskR*bulk2_d0bnd  */
	cuDoubleComplex alpha = {1.0, 0.0};
	cuDoubleComplex beta  = {0.0, 0.0};
	/* 1: 0maskL*bulk1_d0bnd */
	checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
	 				                srebndv1->d0bnd.val, cplxReDofs, d0maskL.val, 1, ssysparam->scbndv->d0bnd.val, cplxReDofs) );
	/* 2: d0maskR*bulk2_d0bnd */
	checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
	 				                srebndv2->d0bnd.val, cplxReDofs, d0maskR.val, 1, tmp1.val, cplxReDofs) );
	/* 1 + 2 */
	checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d0bnd.val, 1) );

	/* sys_d2bnd = d2maskL*bulk1_d0bnd + 2*d1maskL*bulk1_d1bnd + d0maskL*bulk1_d2bnd
				 + d2maskR*bulk2_d0bnd + 2*d1maskR*bulk2_d1bnd + d0maskR*bulk2_d2bnd  */
	/* 1: d2maskL*bulk1_d0bnd */
	checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
	 				                srebndv1->d0bnd.val, cplxReDofs, d2maskL.val, 1, ssysparam->scbndv->d2bnd.val, cplxReDofs) );
	/* 2: 2*d1maskL*bulk1_d1bnd */
	checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
	 				                srebndv1->d1bnd.val, cplxReDofs, d1maskL.val, 1, tmp1.val, cplxReDofs) );
	/* 1 + 2 */
	alpha.x = 2.0;
	checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d2bnd.val, 1) );
	/* 3: d0maskL*bulk1_d2bnd */
	checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
	 				                srebndv1->d2bnd.val, cplxReDofs, d0maskL.val, 1, tmp1.val, cplxReDofs) );
	/* 1 + 2 + 3 */
	alpha.x = 1.0;
	checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d2bnd.val, 1) );
	/* 4: d2maskR*bulk2_d0bnd */
	checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
	 				                srebndv2->d0bnd.val, cplxReDofs, d2maskR.val, 1, tmp1.val, cplxReDofs) );
	/* 1 + 2 + 3 + 4 */
	checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d2bnd.val, 1) );
	/* 5: 2*d1maskR*bulk2_d1bnd */
	checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
	 				                srebndv2->d1bnd.val, cplxReDofs, d1maskR.val, 1, tmp1.val, cplxReDofs) );
	/* 1 + 2 + 3 + 4 + 5 */
	alpha.x = 2.0;
	checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d2bnd.val, 1) );
	/* 6: d0maskR*bulk2_d2bnd */
	checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
	 				                srebndv2->d2bnd.val, cplxReDofs, d0maskR.val, 1, tmp1.val, cplxReDofs) );
	/* 1 + 2 + 3 + 4 + 5 + 6*/
	alpha.x = 1.0;
	checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d2bnd.val, 1) );


	if ( strcmp(model_type, "LP") == 0 )
	{
		tvec<cufftDoubleComplex> d3maskL = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
		tvec<cufftDoubleComplex> d3maskR = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
		tvec<cufftDoubleComplex> d4maskL = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
		tvec<cufftDoubleComplex> d4maskR = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
		tvec<cufftDoubleComplex> d5maskL = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
		tvec<cufftDoubleComplex> d5maskR = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
		tvec<cufftDoubleComplex> d6maskL = fn_tvec_init_g<cufftDoubleComplex> ( xlen );
		tvec<cufftDoubleComplex> d6maskR = fn_tvec_init_g<cufftDoubleComplex> ( xlen );

		kernel_obt_connect_func_d3 <<<numBlocks,  blockSize>>> (d3maskL.val, ssysparam->sGJPv->x.val, smooth, initDist1, 1, xlen );
		kernel_obt_connect_func_d3 <<<numBlocks,  blockSize>>> (d3maskR.val, ssysparam->sGJPv->x.val, smooth, initDist2, 2, xlen );
		kernel_obt_connect_func_d4 <<<numBlocks,  blockSize>>> (d4maskL.val, ssysparam->sGJPv->x.val, smooth, initDist1, 1, xlen );
		kernel_obt_connect_func_d4 <<<numBlocks,  blockSize>>> (d4maskR.val, ssysparam->sGJPv->x.val, smooth, initDist2, 2, xlen );
		kernel_obt_connect_func_d5 <<<numBlocks,  blockSize>>> (d5maskL.val, ssysparam->sGJPv->x.val, smooth, initDist1, 1, xlen );
		kernel_obt_connect_func_d5 <<<numBlocks,  blockSize>>> (d5maskR.val, ssysparam->sGJPv->x.val, smooth, initDist2, 2, xlen );
		kernel_obt_connect_func_d6 <<<numBlocks,  blockSize>>> (d6maskL.val, ssysparam->sGJPv->x.val, smooth, initDist1, 1, xlen );
		kernel_obt_connect_func_d6 <<<numBlocks,  blockSize>>> (d6maskR.val, ssysparam->sGJPv->x.val, smooth, initDist2, 2, xlen );

		/* sys_d4bnd = d4maskL*bulk1_d0bnd + 4*d3maskL*bulk1_d1bnd + 6*d2maskL*bulk1_d2bnd + 4*d1maskL*bulk1_d3bnd + d0maskL*bulk1_d4bnd +
				 	   d4maskR*bulk2_d0bnd + 4*d3maskR*bulk2_d1bnd + 6*d2maskR*bulk2_d2bnd + 4*d1maskR*bulk2_d3bnd + d0maskR*bulk2_d4bnd  */
		/* 1: d4maskL*bulk1_d0bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d0bnd.val, cplxReDofs, d4maskL.val, 1, ssysparam->scbndv->d4bnd.val, cplxReDofs) );
		/* 2: 4*d3maskL*bulk1_d1bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d1bnd.val, cplxReDofs, d3maskL.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 */
		alpha.x = 4.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d4bnd.val, 1) );

		/* 3: 6*d2maskL*bulk1_d2bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d2bnd.val, cplxReDofs, d2maskL.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 */
		alpha.x = 6.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d4bnd.val, 1) );

		/* 4: 4*d1maskL*bulk1_d3bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d3bnd.val, cplxReDofs, d1maskL.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 */
		alpha.x = 4.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d4bnd.val, 1) );

		/* 5: d0maskL*bulk1_d4bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d4bnd.val, cplxReDofs, d0maskL.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 */
		alpha.x = 1.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d4bnd.val, 1) );

		/* 6: d4maskR*bulk2_d0bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d0bnd.val, cplxReDofs, d4maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 */
		alpha.x = 1.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d4bnd.val, 1) );

		/* 7: 4*d3maskR*bulk2_d1bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d1bnd.val, cplxReDofs, d3maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 */
		alpha.x = 4.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d4bnd.val, 1) );

		/* 8: 6*d2maskR*bulk2_d2bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d2bnd.val, cplxReDofs, d2maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 */
		alpha.x = 6.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d4bnd.val, 1) );	
		/* 9: 4*d1maskR*bulk2_d3bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d3bnd.val, cplxReDofs, d1maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 */
		alpha.x = 4.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d4bnd.val, 1) );
		/* 10: d0maskR*bulk2_d4bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d4bnd.val, cplxReDofs, d0maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 */
		alpha.x = 1.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d4bnd.val, 1) );



		/* sys_d6bnd = d6maskL*bulk1_d0bnd + 6*d5maskL*bulk1_d1bnd + 15*d4maskL*bulk1_d2bnd + 20*d3maskL*bulk1_d3bnd + 
																	 15*d2maskL*bulk1_d4bnd + 6 *d1maskL*bulk1_d5bnd + d0maskL*bulk1_d6bnd + 
				 	   d6maskR*bulk2_d0bnd + 6*d5maskR*bulk2_d1bnd + 15*d4maskR*bulk2_d2bnd + 20*d3maskR*bulk2_d3bnd + 
																	 15*d2maskR*bulk2_d4bnd + 6 *d1maskR*bulk2_d5bnd + d0maskR*bulk2_d6bnd  */
		/* 1: d6maskL*bulk1_d0bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d0bnd.val, cplxReDofs, d6maskL.val, 1, ssysparam->scbndv->d6bnd.val, cplxReDofs) );
		/* 2: 6*d3maskL*bulk1_d1bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d1bnd.val, cplxReDofs, d5maskL.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 */
		alpha.x = 6.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );

		/* 3: 15*d4maskL*bulk1_d2bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d2bnd.val, cplxReDofs, d4maskL.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 */
		alpha.x = 15.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );

		/* 4: 20*d3maskL*bulk1_d3bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d3bnd.val, cplxReDofs, d3maskL.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 */
		alpha.x = 20.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );

		/* 5: 15*d2maskL*bulk1_d4bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d4bnd.val, cplxReDofs, d2maskL.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 */
		alpha.x = 15.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );

		/* 6: 6*d1maskL*bulk1_d5bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d5bnd.val, cplxReDofs, d1maskL.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 */
		alpha.x = 6.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );
		/* 7: d0maskL*bulk1_d6bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv1->d6bnd.val, cplxReDofs, d0maskL.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 */
		alpha.x = 1.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );
		/* 8: d6maskR*bulk2_d0bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d0bnd.val, cplxReDofs, d6maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 */
		alpha.x = 1.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );
		/* 9: 6*d5maskR*bulk2_d1bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d1bnd.val, cplxReDofs, d5maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 */
		alpha.x = 6.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );
		/* 10: 15*d4maskR*bulk2_d2bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d2bnd.val, cplxReDofs, d4maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 */
		alpha.x = 15.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );
		/* 11: 20*d3maskR*bulk2_d3bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d3bnd.val, cplxReDofs, d3maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 */
		alpha.x = 20.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );
		/* 12: 15*d2maskR*bulk2_d4bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d4bnd.val, cplxReDofs, d2maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 */
		alpha.x = 15.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );
		/* 13: 6*d1maskR*bulk2_d5bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d5bnd.val, cplxReDofs, d1maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 + 13 */
		alpha.x = 6.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );
		/* 14: 1*d0maskR*bulk2_d6bnd */
		checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
										srebndv2->d6bnd.val, cplxReDofs, d0maskR.val, 1, tmp1.val, cplxReDofs) );
		/* 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 + 13 + 14 */
		alpha.x = 1.0;
		checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, tmp1.val, 1, ssysparam->scbndv->d6bnd.val, 1) );


		fn_tvec_free_g<cufftDoubleComplex> ( d3maskL );
		fn_tvec_free_g<cufftDoubleComplex> ( d3maskR );
		fn_tvec_free_g<cufftDoubleComplex> ( d4maskL );
		fn_tvec_free_g<cufftDoubleComplex> ( d4maskR );
		fn_tvec_free_g<cufftDoubleComplex> ( d5maskL );
		fn_tvec_free_g<cufftDoubleComplex> ( d5maskR );
		fn_tvec_free_g<cufftDoubleComplex> ( d6maskL );
		fn_tvec_free_g<cufftDoubleComplex> ( d6maskR );
	}

	fn_tvec_free_g<cufftDoubleComplex> ( d0maskL );
	fn_tvec_free_g<cufftDoubleComplex> ( d0maskR );
	fn_tvec_free_g<cufftDoubleComplex> ( d1maskL );
	fn_tvec_free_g<cufftDoubleComplex> ( d1maskR );
	fn_tvec_free_g<cufftDoubleComplex> ( d2maskL );
	fn_tvec_free_g<cufftDoubleComplex> ( d2maskR );
	fn_tvec_free_g<cufftDoubleComplex> ( tmp1 );
}



/**
 * \brief	Construct initial value;
 *			connect the two bulk phases (in the common space);
 */
void fn_connect_init_value (	stu_bulk_param		*sbulkparam1,
								stu_bulk_param		*sbulkparam2,
								stu_system_param	*ssysparam )
{
	/* load parameters; */
	int nd			= ssysparam->scbndv->nd; 
	int xlen		= ssysparam->scbndv->xlen;
	int Four_num	= ssysparam->Four_num;
	int cplxReDofs	= ssysparam->cplxReDofs;
	int dimRePhy	= ssysparam->dimRePhy;
	int dimReCpt	= ssysparam->dimReCpt;
	double smooth	= ssysparam->smooth;
	double initDist1 = ssysparam->initDist1;	// the end position of left bulk phase;
	double initDist2 = ssysparam->initDist2;	// the end position of right bulk phase;

	int rhsLen = nd*cplxReDofs;
	int bndLen = xlen*cplxReDofs;

	cuDoubleComplex alpha = {1.0, 0.0};
	cuDoubleComplex beta  = {0.0, 0.0};

	tvec<cufftDoubleComplex> rhoCplx1       = fn_tvec_init_g <cufftDoubleComplex> (bndLen);
	tvec<cufftDoubleComplex> rhoCplx11      = fn_tvec_init_g <cufftDoubleComplex> (bndLen);
	tvec<cufftDoubleComplex> rhoCplx2       = fn_tvec_init_g <cufftDoubleComplex> (bndLen);
	tvec<cufftDoubleComplex> rhoCplx22      = fn_tvec_init_g <cufftDoubleComplex> (bndLen);
	tvec<cufftDoubleComplex> rhoJCplx_trans = fn_tvec_init_g <cufftDoubleComplex> (rhsLen);

	/* calculate initial values, Ju = (1-b(x)) Ju1 + b(x) Ju2; */
	/* Ju1 */
	checkCudaErrors( cublasZgemm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxReDofs, xlen, nd, 
								    &alpha, sbulkparam1->srebndv->rhoJCplx.val, cplxReDofs, ssysparam->sGJPv->d0JJ_Z.val, nd, 
								    &beta, rhoCplx1.val, cplxReDofs) );
	/* Ju2 */
	checkCudaErrors( cublasZgemm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxReDofs, xlen, nd, 
								    &alpha, sbulkparam2->srebndv->rhoJCplx.val, cplxReDofs, ssysparam->sGJPv->d0JJ_Z.val, nd, 
								    &beta, rhoCplx2.val, cplxReDofs) );
	/* maskL = 1-b(x), maskR = b(x) */
	tvec<cufftDoubleComplex> maskL = fn_tvec_init_g <cufftDoubleComplex> (xlen);
	tvec<cufftDoubleComplex> maskR = fn_tvec_init_g <cufftDoubleComplex> (xlen);
    int blockSize = 256;
    int numBlocks = (xlen + blockSize - 1) / blockSize;
	kernel_obt_connect_func_d0 <<<numBlocks,  blockSize>>> (maskL.val, ssysparam->sGJPv->x.val, smooth, initDist1, 1, xlen );
	kernel_obt_connect_func_d0 <<<numBlocks,  blockSize>>> (maskR.val, ssysparam->sGJPv->x.val, smooth, initDist2, 2, xlen );

	/* (1-b(x)) Ju1: rhoCplx11, b(x) Ju2: rhoCplx22 */
	checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
					                rhoCplx1.val, cplxReDofs, maskL.val, 1, rhoCplx11.val, cplxReDofs) );
	checkCudaErrors( cublasZdgmm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, cplxReDofs, xlen, 
					                rhoCplx2.val, cplxReDofs, maskR.val, 1, rhoCplx22.val, cplxReDofs) );

	
	/* Ju = (1-b(x)) Ju1 + b(x) Ju2, Ju: rhoCplx22 */
	checkCudaErrors( cublasZaxpy(   ssysparam->scbndv->cuBlasHandle, xlen*cplxReDofs, &alpha, rhoCplx11.val, 1, rhoCplx22.val, 1) );


	/* rhs: [J'diag(w)  * Ju]',  */
	tvec<cufftDoubleComplex> rhs = fn_tvec_init_g <cufftDoubleComplex> (rhsLen);
	checkCudaErrors( cublasZgemm(   ssysparam->scbndv->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_T, nd, cplxReDofs, xlen,
								    &alpha, ssysparam->sGJPv->d0JJw_Z.val, nd, rhoCplx22.val, cplxReDofs,  &beta, rhs.val, nd) );

	/* solve [d0JJ, d0JJ]u = [d0JJ, d0JJ u] */
	cusparseMatDescr_t descrA;
	checkCudaErrors( cusparseCreateMatDescr(&descrA) );
	checkCudaErrors( cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_GENERAL) );
	checkCudaErrors( cusparseSetMatIndexBase(descrA, CUSPARSE_INDEX_BASE_ZERO) );

	/* innSMatd0JJ; */
	tCSRmat<double> G0innd0JJ   = fn_tCSRmat_init_g <double> (	rhsLen, rhsLen, cplxReDofs*ssysparam->sGJPv->innSMatd0JJ.nnz );
	tvec<cufftDoubleComplex> G0innd0JJ_Z = fn_tvec_init_g <cufftDoubleComplex> (G0innd0JJ.nnz);
	numBlocks = (cplxReDofs - 1) / blockSize + 1;
	kernel_diag_CSRmat <<<numBlocks, blockSize>>> (	ssysparam->sGJPv->innSMatd0JJ.IA,
													ssysparam->sGJPv->innSMatd0JJ.JA,	
													ssysparam->sGJPv->innSMatd0JJ.val,
													G0innd0JJ.IA,
													G0innd0JJ.JA,
													G0innd0JJ.val,
													nd, nd, ssysparam->sGJPv->innSMatd0JJ.nnz,
													cplxReDofs );
	numBlocks = (G0innd0JJ.nnz - 1) / blockSize + 1;
	kernel_tvec_D2Z <<<numBlocks, blockSize>>> (G0innd0JJ.val, G0innd0JJ_Z.val, G0innd0JJ.nnz);
	

	/* Batched small-scale solver */
	// fn_cusolverSpZcsrlsvcholsvBatched ( G0innd0JJ_Z, G0innd0JJ, rhs, rhoJCplx_trans, descrA,
	// 									ssysparam->scbndv->cuSolverHandle, nd, cplxReDofs, ssysparam->sGJPv->innSMatd0JJ.nnz );
		
	int singularity;
	checkCudaErrors( cusolverSpZcsrlsvchol( ssysparam->scbndv->cuSolverHandle, 
										rhsLen, G0innd0JJ.nnz, 
										descrA, 
										G0innd0JJ_Z.val, G0innd0JJ.IA, G0innd0JJ.JA, 
										rhs.val,
										1e-6,     
										0,        
										rhoJCplx_trans.val, 
										&singularity) );

	checkCudaErrors( cublasZgeam(   ssysparam->scbndv->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, cplxReDofs, nd,
								    &alpha, rhoJCplx_trans.val, nd, 
								    &beta,  rhoJCplx_trans.val, cplxReDofs, ssysparam->scbndv->rhoJCplx.val, cplxReDofs) );


	fn_tvec_free_g<cufftDoubleComplex> (maskL);
	fn_tvec_free_g<cufftDoubleComplex> (maskR);
	fn_tvec_free_g<cufftDoubleComplex> (rhoCplx1);
	fn_tvec_free_g<cufftDoubleComplex> (rhoCplx2);
	fn_tvec_free_g<cufftDoubleComplex> (rhoCplx11);
	fn_tvec_free_g<cufftDoubleComplex> (rhoCplx22);
    fn_tvec_free_g<cufftDoubleComplex> (rhoJCplx_trans);
	fn_tvec_free_g<cufftDoubleComplex> (rhs);
	fn_tvec_free_g<cufftDoubleComplex> (G0innd0JJ_Z);
	fn_tCSRmat_free_g <double> 		   (G0innd0JJ);

	checkCudaErrors( cusparseDestroyMatDescr(descrA) );
}


/**
 * \brief CUDA kernel: Compute the smooth connection mask function and store the result as the real part of a complex vector.
 */
__global__ void kernel_obt_connect_func_d0 (    cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx < xlen) {
		mask[idx].x = 0.5 * ( 1.0 + pow(-1, sflag)* tanh(smooth * (x[idx] - initDist)) );
		mask[idx].y = 0.0;
	}
}


/**
 * \brief CUDA kernel: Compute the first derivative of the smooth connection mask function and store the result as the real part of a complex vector.
 */
__global__ void kernel_obt_connect_func_d1 ( cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx < xlen) {
		mask[idx].x = pow(-1, sflag) * 0.5*smooth * ( 1.0 - pow(tanh(smooth * (x[idx] - initDist)),2) );
		mask[idx].y = 0.0;
	}
}


/**
 * \brief CUDA kernel: Compute the second derivative of the smooth connection mask function and store the result as the real part of a complex vector.
 */
__global__ void kernel_obt_connect_func_d2 ( cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx < xlen) {
		mask[idx].x = pow(-1, sflag) * pow(smooth,2) * ( pow(tanh(smooth * (x[idx] - initDist)),3) - tanh(smooth * (x[idx] - initDist)) );
		mask[idx].y = 0.0;
	}
}

/**
 * \brief CUDA kernel: Compute the third derivative of the smooth connection mask function and store the result as the real part of a complex vector.
 */
__global__ void kernel_obt_connect_func_d3 ( cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx < xlen) {
		int coeff	= pow(-1, sflag);	// minus or plus;
		double xlr	= smooth * (x[idx] - initDist);
		double mxlr = tanh(xlr);
		mask[idx].x = -coeff * pow(smooth,3) * ( 3.0*pow(mxlr,4) - 4.0*pow(mxlr,2) + 1.0 );
		mask[idx].y = 0.0;
	}
}

/**
 * \brief CUDA kernel: Compute the fourth derivative of the smooth connection mask function and store the result as the real part of a complex vector.
 */
__global__ void kernel_obt_connect_func_d4 ( cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx < xlen) {
		int coeff	= pow(-1, sflag);	// minus or plus;
		double xlr	= smooth * (x[idx] - initDist);
		double mxlr = tanh(xlr);
		mask[idx].x = coeff * 4.0*pow(smooth,4) * mxlr * ( 3.0*pow(mxlr,4) - 5.0*pow(mxlr,2) + 2.0 );
		mask[idx].y = 0.0;
	}
}

/**
 * \brief CUDA kernel: Compute the fifth derivative of the smooth connection mask function and store the result as the real part of a complex vector.
 */
__global__ void kernel_obt_connect_func_d5 ( cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx < xlen) {
		int coeff	= pow(-1, sflag);	// minus or plus;
		double xlr	= smooth * (x[idx] - initDist);
		double mxlr = tanh(xlr);
		mask[idx].x = -coeff * pow(smooth,5) * ( 60.0*pow(mxlr,6) - 120.0*pow(mxlr,4) + 68.0*pow(mxlr,2) - 8.0 );
		mask[idx].y = 0.0;
	}
}

/**
 * \brief CUDA kernel: Compute the sixth derivative of the smooth connection mask function and store the result as the real part of a complex vector.
 */
__global__ void kernel_obt_connect_func_d6 ( cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx < xlen) {
		int coeff	= pow(-1, sflag);	// minus or plus;
		double xlr	= smooth * (x[idx] - initDist);
		double mxlr = tanh(xlr);
		mask[idx].x = coeff * 8.0*pow(smooth,6) * mxlr * 
						( 45.0*pow(mxlr,6) - 105.0*pow(mxlr,4) + 77.0*pow(mxlr,2) - 17.0 );
		mask[idx].y = 0.0;
	}
}


/**
 * \brief	Release memory about bulk phases;
 */
void fn_total_bulk_memory_free	(stu_bulk_param		*sbulkparam)
{
	fn_bnd_memory_free  ( sbulkparam->srebndv, "total" );
	fn_bulk_memory_free ( sbulkparam, "project bulk" );
	fn_bulk_memory_free ( sbulkparam, "bulk param" );
}
