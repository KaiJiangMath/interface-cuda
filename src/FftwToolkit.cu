/*! \file	FftwToolkit.cu
 *
 *  \brief	FFTW tool;
 *
 */


#include "Head.h"
#include "DataOperators.h"
#include "Mytimer.h"
#include "Functs.h"


/**
 * \brief	Obtain the Fourier integer index k[cplxDofs, dimCpt];
 */
void fn_obt_kIndex	(	tvec<double>		indKspace,
						tvec<int>			NCpt )
{
	int cplxDofs = indKspace.row;
	int dimCpt 	 = indKspace.col;
	
	int blockSize = 256;
    int numBlocks = (indKspace.len + blockSize - 1) / blockSize;
	kernel_obt_kIndex <<<numBlocks, blockSize>>>(	indKspace.val, 
													NCpt.val,
													cplxDofs,
													dimCpt );	
}

/**
 * \brief Compute the integer Fourier index k for each mode and each dimension.
 */
__global__ void kernel_obt_kIndex ( 	double		*indKspace, 
									  	int			*NCpt,
									  	int			cplxDofs,
									  	int			dimCpt )
{
	int ele = blockIdx.x * blockDim.x + threadIdx.x;
	if (ele < cplxDofs*dimCpt)
	{
		int row = ele / dimCpt;
		int col = ele % dimCpt;
		int Four_num = NCpt[0];

		int kk = (row / int(pow(Four_num, dimCpt-col-1)) ) % Four_num;
		
		if ( kk >= Four_num/2 ) 
			indKspace[ele] = kk - Four_num;
		else
			indKspace[ele] = kk;
	}
}



/**
 * \brief	Calculation of convolution of pow('src', order);
 */
void fn_convolution		(	tvec<cufftDoubleComplex>	src,
							tvec<cufftDoubleComplex>	orig, 
							stu_cufft_var				*sfftv,
							int							order )
{
	int cplxDofs = sfftv->indKspace.row;
	int dimCpt	 = sfftv->indKspace.col;

	if ( dimCpt == 2 || dimCpt == 3 )
	{
		/* src -->ifft--> Rtmp*/
		checkCudaErrors( cufftExecZ2Z(	sfftv->cufftPlan, src.val, sfftv->fftw_Rtmp.val, CUFFT_INVERSE) );
		/* Ctmp = Rtmp^order */
		fn_Ztvec_order ( sfftv->fftw_Rtmp, sfftv->fftw_Ctmp, order );
		/* Ctmp -->fft--> orig */
		checkCudaErrors( cufftExecZ2Z(	sfftv->cufftPlan, sfftv->fftw_Ctmp.val, orig.val, CUFFT_FORWARD) );
	}
	else if ( dimCpt == 4 )
	{
		if (src.len == cplxDofs)
		{
			cufftExecZ2Z(	sfftv->cufftPlan, src.val, sfftv->fftw_Ctmp.val, CUFFT_INVERSE);
			cufftExecZ2Z(	sfftv->cufftPlan2, sfftv->fftw_Ctmp.val, sfftv->fftw_Rtmp.val, CUFFT_INVERSE);
			fn_Ztvec_order ( sfftv->fftw_Rtmp, sfftv->fftw_Ctmp, order );
			cufftExecZ2Z(	sfftv->cufftPlan, sfftv->fftw_Ctmp.val, sfftv->fftw_Rtmp.val, CUFFT_FORWARD);
			cufftExecZ2Z(	sfftv->cufftPlan2, sfftv->fftw_Rtmp.val, orig.val, CUFFT_FORWARD);
		}
		else
		{
			int bndLen = src.len;
			int xlen = bndLen/cplxDofs;
			int Four_num = pow(cplxDofs, 1.0/dimCpt) +0.5;
			cufftExecZ2Z(	sfftv->cufftPlan, src.val, sfftv->fftw_Rtmp.val, CUFFT_INVERSE);
			int blockSize = 256;
			int numBlocks = (bndLen + blockSize - 1) / blockSize;
			/* mat(xlen, k1, k2, k3, k4) to mat(xlen, k3, k4, k1, k2) */
			kernel_rearrange <<<numBlocks, blockSize>>>( sfftv->fftw_Rtmp.val, sfftv->fftw_Ctmp.val, 
															xlen, Four_num*Four_num, Four_num*Four_num);
			cufftExecZ2Z(	sfftv->cufftPlan, sfftv->fftw_Ctmp.val, sfftv->fftw_Rtmp.val, CUFFT_INVERSE);
			fn_Ztvec_order ( sfftv->fftw_Rtmp, sfftv->fftw_Ctmp, order );
			cufftExecZ2Z(	sfftv->cufftPlan, sfftv->fftw_Ctmp.val, sfftv->fftw_Rtmp.val, CUFFT_FORWARD);
			kernel_rearrange <<<numBlocks, blockSize>>>( sfftv->fftw_Rtmp.val, sfftv->fftw_Ctmp.val, 
															xlen, Four_num*Four_num, Four_num*Four_num);
			cufftExecZ2Z(	sfftv->cufftPlan, sfftv->fftw_Ctmp.val, orig.val, CUFFT_FORWARD);
		}
		
	}
	else
		printf("dimCpt = %d is not supported!\n", dimCpt);

	double alpha = 1.0/cplxDofs;
	checkCudaErrors( cublasZdscal( sfftv->cuBlasHandle, src.len, &alpha, orig.val, 1) );
}


/* 
* \brief output[x,z,y] = input[x,y,z]
*
*/
__global__ void kernel_rearrange (cufftDoubleComplex* input, cufftDoubleComplex* output, int n1, int n2, int n3)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n1*n2*n3) {
        int i = idx / (n2 * n3);
		int j = (idx / n3) % n2;
		int k = idx % n3;
		output[i * n2 * n3 + k * n2 + j] = input[i * n2 * n3 + j * n3 + k];
    }
}

