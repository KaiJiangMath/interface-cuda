#ifndef __DataOperators_h
#define __DataOperators_h

#include "Head.h"
#include "Data.h"

/*---------------------------------*/
/*--      Public Functions       --*/
/*---------------------------------*/

/* --------------------		Dense matrix (vector)	--------------------*/

/**
 * \brief	Initialization of 'tvec' vector;
 *
 * <typename T>:	int, float, double, fftw_complex;
 *
 */
template <typename T>
tvec<T> fn_tvec_init_c ( int len )
{
	tvec<T> src;
	src.row = 1;
	src.col = 1;
	src.len = len;
	src.val = (T *) malloc( sizeof(T) * len );
	return src;
}

/**
 * \brief	Initialization of 'tvec' vector in gpu;
 *
 * <typename T>:	int, float, double, cufftDoubleComplex;
 *
 */
template <typename T>
tvec<T> fn_tvec_init_g ( int len )
{
	tvec<T> src;
	src.row = 1;
	src.col = 1;
	src.len = len;
	checkCudaErrors(cudaMalloc((void**)&src.val, sizeof(T) * len));
	return src;
}

/**
 * \brief	Set zero of a 'tvec' vector;
 *
 * <typename T>:	int, float, double;
 *
 */
template <typename T>
void fn_tvec_setZero_c ( tvec<T> src )
{
	for ( int i = 0; i < src.len; i++ )
		src.val[i] = 0;
}



/**
 * \brief	Release memory of 'tvec' vector;
 *
 * <typename T>:	int, float, double, fftw_complex;
 *
 */
template <typename T>
void fn_tvec_free_c ( tvec<T> src )
{
	free ( src.val );
}

/**
 * \brief	Release memory of 'tvec' vector in gpu;
 *
 * <typename T>:	int, float, double, cufftDoubleComplex;
 *
 */
template <typename T>
void fn_tvec_free_g ( tvec<T> src )
{
	checkCudaErrors(cudaFree ( src.val ));
}


/**
 * \brief	Initialization of 'tmat' matrix;
 *
 * <typename T>:	int, float, double, fftw_complex;
 *
 */
template <typename T>
tmat<T> fn_tmat_init ( int row, int col )
{
	tmat<T> src;
	src.row = row;
	src.col = col;
	src.ele = row * col;
	src.val = (T **) malloc( sizeof(T *) * row );
	for ( int i = 0; i < row; i++ )
		src.val[i] = (T *) malloc( sizeof(T) * col );
	return src;
}


/**
 * \brief	Set zero of 'tmat' matrix;
 *
 * <typename T>:	int, float, double;
 *
 */
template <typename T>
void fn_tmat_setZero ( tmat<T> src )
{
	for ( int i = 0; i < src.row; i++ )
		for ( int j = 0; j < src.col; j++ )
			src.val[i][j] = 0;
}


/**
 * \brief	Set identity matrix of 'tmat' matrix;
 *
 * <typename T>:	int, float, double;
 *
 */
template <typename T>
void fn_tmat_setIdentity ( tmat<T> src )
{
	if ( src.row == src.col )
	{
		for ( int i = 0; i < src.row; i++ )
		{
			for ( int j = 0; j < src.col; j++ )
			{
				if ( i == j )
					src.val[i][j] = 1;
				else
					src.val[i][j] = 0;
			}
		}
	}
	else
		printf("Error using 'fn_tmat_setIdentity'.\n");
}

/**
 * \brief	Copy 'tmat' matrix;
 *
 * <typename T>:	int, float, double;
 *
 */
template <typename T>
void fn_tmat_copy ( tmat<T> dst, tmat<T> src )
{
	for ( int i = 0; i < src.row; i++ )
		for ( int j = 0; j < src.col; j++ )
			dst.val[i][j] = src.val[i][j];
}


/**
 * \brief	Result of adding two 'tmat' matrices;
 *
 * <typename T>:	int, float, double;
 *
 */
template <typename T>
void fn_tmat_add ( tmat<T> dst, tmat<T> src, T dstCoeff, T srcCoeff )
{
	for ( int i = 0; i < dst.row; i++ )
		for ( int j = 0; j < dst.col; j++ )
			dst.val[i][j] = dstCoeff*dst.val[i][j] + srcCoeff*src.val[i][j];
}


/**
 * \brief	matrix 'lhs' multiplies matrix 'rhs'; result is lrhs;
 *
 * <typename T>:	int, float, double;
 *
 * \note!	lhs.col must be equal to rhs.row;
 *
 */
template <typename T>
void fn_tmat_multiply ( tmat<T> lhs, tmat<T> rhs, tmat<T> lrhs )
{
	for ( int i = 0; i < lhs.row; i++ )
	{
		for ( int j = 0; j < rhs.col; j++ )
		{
			lrhs.val[i][j] = 0;
			for ( int k = 0; k < lhs.col; k++ )
				lrhs.val[i][j] += lhs.val[i][k] * rhs.val[k][j];
		}
	}
}


/**
 * \brief	The inner product of two 'tmat' matrices;
 *
 * <typename T>:	int, float, double;
 *
 */
template <typename T>
T fn_tmat_inner ( tmat<T> lhs, tmat<T> rhs )
{
	T rslt = 0;
	for ( int i = 0; i < lhs.row; i++ )
		for ( int j = 0; j < rhs.col; j++ )
			rslt += lhs.val[i][j] * rhs.val[i][j];
	return rslt;
}

/**
 * \brief	Maximal absolute value of a 'tmat' matrix;
 *
 * <typename T>:	int, float, double;
 *
 */
template <typename T>
T fn_tmat_maxAbs ( tmat<T> src )
{
	T tmp, rslt;
	rslt = 0;
	for ( int i = 0; i < src.row; i++ )
	{
		for ( int j = 0; j < src.col; j++ )
		{
			tmp = fabs(src.val[i][j]);
			rslt = ( rslt > tmp ? rslt : tmp );
		}
	}
	return rslt;
}


/**
 * \brief	Print 'tmat' matrix;
 *
 * <typename T>:	float, double;
 *
 */
template <typename T>
void fn_tmat_print ( tmat<T> src )
{
	/* print data; */
	printf("nrow = %d, ncol = %d, nnz = %d\n", src.row, src.col, src.ele);
	for ( int i = 0; i < src.row; i++ )
	{
		for ( int j = 0; j < src.col; j++ )
			printf("%+.10E\t", src.val[i][j]);
		printf("\n");
	}
}


/**
 * \brief	Release memory of 'tmat' matrix;
 *
 * <typename T>:	int, float, double, fftw_complex;
 *
 */
template <typename T>
void fn_tmat_free ( tmat<T> src )
{
	for ( int i = 0; i < src.row; i++ )
		free ( src.val[i] );
	free ( src.val );
}



/**
 * \brief	Initialization of sparse matrix of <typename T> type in CSR format in gpu;
 *
 * <typename T>:	int, float, double, cufftDoubleComplex;
 *
 * \param	src:	sparse matrix of <typename T> type in CSR format;
 * \param	row:	row number of matrix 'src';
 * \param	col:	column of matrix 'src';
 * \param	nnz:	number of nonzero entries;
 */
template <typename T>
tCSRmat<T> fn_tCSRmat_init_g ( int row, int col, int nnz )
{
	tCSRmat<T> src;
	src.row = row;
	src.col = col;
	src.nnz = nnz;
	checkCudaErrors(cudaMalloc((void**)&src.IA, sizeof(int) * (row+1)));
	checkCudaErrors(cudaMalloc((void**)&src.JA, sizeof(int) * nnz));
	checkCudaErrors(cudaMalloc((void**)&src.val, sizeof(T) * nnz));
    // Copy 0 to the first element of the device array
	int zero = 0;
    cudaMemcpy(src.IA, &zero, sizeof(int), cudaMemcpyHostToDevice);
	return src;
}

/**
 * \brief	Release memory of sparse matrix in CSR format in gpu;
 *
 * <typename T>:	int, float, double, cufftDoubleComplex;
 *
 */
template <typename T>
void fn_tCSRmat_free_g ( tCSRmat<T> src )
{
	checkCudaErrors( cudaFree(src.IA) );
	checkCudaErrors( cudaFree(src.JA) );
	checkCudaErrors( cudaFree(src.val) );
}



template <typename T>
void fn_tvec_H2D ( tvec<T> src,	tvec<T> rslt )
{
	checkCudaErrors( cudaMemcpy( rslt.val, src.val, sizeof(T)*src.len, cudaMemcpyHostToDevice ) );
}


template <typename T>
void fn_mat2tvec_H2D ( tmat<T> src,	tvec<T> rslt )
{
	T *src_linear = (T*)malloc(sizeof(T)*src.row*src.col);
	for ( int i = 0; i < src.row; i++ )
	{
		for ( int j = 0; j < src.col; j++ )
		{
			src_linear[i*src.col + j] = src.val[i][j];
		}
	}
	rslt.row = src.row;
	rslt.col = src.col;
	checkCudaErrors(cudaMemcpy(rslt.val, src_linear, sizeof(T)*src.row*src.col, cudaMemcpyHostToDevice));
	free(src_linear);
}




#endif
