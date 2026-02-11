/*! \file	MemFree.cpp
 *
 * \brief	Release memory;
 */

#include "Head.h"
#include "Data.h"
#include "DataOperators.h"
#include "Functs.h"

/**
 * \brief	Release memory about bulk phases;
 *
 * \param	sbulkparam:		the structure body for bulk phases;
 * \param	memType:		the type of memory;
 */
void fn_bulk_memory_free	( stu_bulk_param	*sbulkparam,
								const char		*memType )
{
	if ( strcmp(memType, "bulk param") == 0 )
	{
		fn_tvec_free_g<int>	 ( sbulkparam->NCpt );
		fn_tvec_free_c<double> ( sbulkparam->rotate_angle_c );
		fn_tvec_free_c<double> ( sbulkparam->transl_var_c );
		fn_tvec_free_g<double> ( sbulkparam->scale_val );

		fn_tmat_free  <int>	 ( sbulkparam->initIndex_c );
		fn_tvec_free_g<int>	 ( sbulkparam->initIndex );
		fn_tvec_free_c<cufftDoubleComplex> ( sbulkparam->initCoeff_c );
		fn_tvec_free_g<cufftDoubleComplex> ( sbulkparam->initCoeff );

		fn_tmat_free  <double> ( sbulkparam->rcpBox_c );
		fn_tvec_free_g<double> ( sbulkparam->rcpBox	 );
		fn_tvec_free_g<double> ( sbulkparam->dirBox	 );
		fn_tvec_free_g<double> ( sbulkparam->projMat );
		fn_tvec_free_g<double> ( sbulkparam->rotateMat );
		fn_tvec_free_g<double> ( sbulkparam->rotateProjBoxMat );

		fn_tvec_free_g<double> ( sbulkparam->translVec );
		fn_tvec_free_g<double> ( sbulkparam->translProjBoxVec );

		checkCudaErrors( cublasDestroy_v2	( sbulkparam->cuBlasHandle));
	}
	else if ( strcmp(memType, "stable bulk") == 0 )
	{
		fn_tvec_free_g<double> 	   ( sbulkparam->sfftv->Gsquare );

		fn_tvec_free_g<cufftDoubleComplex> ( sbulkparam->sfftv->gradient );
		fn_tvec_free_g<cufftDoubleComplex> ( sbulkparam->sfftv->fftw_Ctmp );
		fn_tvec_free_g<cufftDoubleComplex> ( sbulkparam->sfftv->fftw_Rtmp );
		fn_tvec_free_g<cufftDoubleComplex> ( sbulkparam->sfftv->quadTerm );
		fn_tvec_free_g<cufftDoubleComplex> ( sbulkparam->sfftv->cubTerm );
		fn_tvec_free_g<cufftDoubleComplex> ( sbulkparam->sfftv->quarTerm );

		checkCudaErrors( cublasDestroy_v2	( sbulkparam->sfftv->cuBlasHandle ));
		checkCudaErrors( cufftDestroy		( sbulkparam->sfftv->cufftPlan ) );
		if ( sbulkparam->dimCpt > 3 )
			checkCudaErrors( cufftDestroy		( sbulkparam->sfftv->cufftPlan2 ) );
	}
	else if ( strcmp(memType, "project bulk") == 0 )
	{
		fn_tvec_free_g<cufftDoubleComplex>	( sbulkparam->sfftv->rhoCplx );
		fn_tvec_free_g<double>     			( sbulkparam->sfftv->indKspace );
		fn_tvec_free_g<double>	   			( sbulkparam->sfftv->projPlane );
	}
}



/**
 * \brief	Release memory after 'CommonFourGJP';
 */
void fn_bnd_memory_free		   (	stu_bnd_var		*sbndv,
									const char		*memType )
{
	fn_tvec_free_g <cufftDoubleComplex> (sbndv->rhoJCplx);
	fn_tvec_free_g <cufftDoubleComplex> (sbndv->d0bnd);
	fn_tvec_free_g <cufftDoubleComplex> (sbndv->d2bnd);
	checkCudaErrors( cublasDestroy_v2	(sbndv->cuBlasHandle));
	checkCudaErrors( cusolverSpDestroy	(sbndv->cuSolverHandle));
	if ( strcmp(model_type, "LP") == 0 )
	{
		fn_tvec_free_g <cufftDoubleComplex> (sbndv->d4bnd);
		fn_tvec_free_g <cufftDoubleComplex> (sbndv->d6bnd);
	}

	if ( strcmp(memType, "total") == 0 )
	{
		fn_tvec_free_g <cufftDoubleComplex> (sbndv->d1bnd);
		if ( strcmp(model_type, "LP") == 0 )
		{
			fn_tvec_free_g <cufftDoubleComplex> (sbndv->d3bnd);
			fn_tvec_free_g <cufftDoubleComplex> (sbndv->d5bnd);
		}
	}
}


/**
 * \brief	Release memory about GJPs;
 */
void fn_GJP_memory_free ( stu_GJP_var	*sGJPv )
{
	fn_tvec_free_g <double> ( sGJPv->x );
	fn_tvec_free_g <double> ( sGJPv->w );
	
	fn_tvec_free_g <cufftDoubleComplex> ( sGJPv->w_Z );
	fn_tvec_free_g <cufftDoubleComplex> ( sGJPv->d0JJ_Z );
	fn_tvec_free_g <cufftDoubleComplex> ( sGJPv->d2JJ_Z );
	fn_tvec_free_g <cufftDoubleComplex> ( sGJPv->d0JJw_Z );

	fn_tCSRmat_free_g <double> ( sGJPv->innSMatd0JJ );
	fn_tCSRmat_free_g <double> ( sGJPv->innSMatd1JJ );
	fn_tCSRmat_free_g <double> ( sGJPv->innSMatd2JJ );
	if ( strcmp(model_type, "LP") == 0 )
	{
		fn_tvec_free_g <cufftDoubleComplex> ( sGJPv->d4JJ_Z );
		fn_tCSRmat_free_g <double> ( sGJPv->innSMatd3JJ );
		fn_tCSRmat_free_g <double> ( sGJPv->innSMatd4JJ );
	}

	checkCudaErrors( cusparseDestroy(sGJPv->cuSparseHandle) );
	checkCudaErrors( cublasDestroy_v2(sGJPv->cuBlasHandle) );
}


/**
 * \brief	Release memory about the interface system;
 */
void fn_system_memory_free ( stu_system_param		*ssysparam )
{
	fn_tvec_free_g 	<int>			( ssysparam->NCpt );
	fn_tvec_free_g  <double> 		( ssysparam->scale_val );

	fn_tvec_free_g	<double>		( ssysparam->rotateProjBoxMat );

	fn_tvec_free_g	<double>		( ssysparam->sfftv->indKspace );
	fn_tvec_free_g	<double>		( ssysparam->sfftv->projPlane );
	fn_tvec_free_g	<double>		( ssysparam->sfftv->Gsquare );

	fn_tvec_free_g	<cufftDoubleComplex>	( ssysparam->sfftv->rhoCplx );
	fn_tvec_free_g	<cufftDoubleComplex>	( ssysparam->sfftv->fftw_Ctmp );
	fn_tvec_free_g	<cufftDoubleComplex>	( ssysparam->sfftv->fftw_Rtmp );
	fn_tvec_free_g	<cufftDoubleComplex>	( ssysparam->sfftv->gradient );
	fn_tvec_free_g	<cufftDoubleComplex>	( ssysparam->sfftv->quadTerm );
	fn_tvec_free_g	<cufftDoubleComplex>	( ssysparam->sfftv->cubTerm );
	fn_tvec_free_g	<cufftDoubleComplex>	( ssysparam->sfftv->quarTerm );

	checkCudaErrors( cublasDestroy_v2(ssysparam->sfftv->cuBlasHandle) );
	checkCudaErrors( cufftDestroy(ssysparam->sfftv->cufftPlan) );
	

	fn_tvec_free_g	<cufftDoubleComplex> 	( ssysparam->iter_rho_rhs );
	fn_tvec_free_g	<cufftDoubleComplex> 	( ssysparam->iter_entropy_rhs );
	fn_tvec_free_g	<cufftDoubleComplex> 	( ssysparam->interact_bnd_grad );
	fn_tvec_free_g	<cufftDoubleComplex>	( ssysparam->grad_err );
	fn_tvec_free_g  <cufftDoubleComplex>	( ssysparam->massVec );

	fn_tCSRmat_free_g <double>		( ssysparam->iter_matrix );
	fn_tCSRmat_free_g <double>		( ssysparam->interact_grad );


	checkCudaErrors( cublasDestroy_v2(ssysparam->cuBlasHandle) );
	checkCudaErrors( cusparseDestroy(ssysparam->cuSparseHandle) );
	checkCudaErrors( cusolverSpDestroy(ssysparam->cuSolverHandle) );
}

