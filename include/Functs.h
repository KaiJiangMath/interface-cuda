#ifndef __Functs_h
#define __Functs_h

#include "Data.h"
#include "Head.h"

/*----------------- In file: MainCollect.cpp -----------------*/
/* Calculation of the stable interface structure; */
extern void fn_main_stable_interface ( );

/* Display density according to the file about 'rhoJCplx'; */
extern void fn_main_disp_system_density ( );

/* Generate parameter files in batches; */
extern void fn_param_batch ( );

/* char to str; */
string charToStr (char *contentChar);

/*----------------- In file: MainCollect.cpp -----------------*/

/*----------------- In file: AuxInput.cpp -------------------*/
/* Read 'main_type' from the parameter file; */
extern void fn_obt_main_type (  );


/* The main code of input parameters; */
extern void fn_param_input					(	stu_bulk_param		*sbulkparam1,
												stu_bulk_param		*sbulkparam2,
												stu_system_param	*ssysparam );
                                            
/* Read input parameters from disk file; */
extern void fn_stu_bulk_param_input			(	const char			*fname,
												stu_bulk_param		*sbulkparam );

/* Read input parameters from disk file; */
extern void fn_bulk_nature_param_input		(	stu_bulk_param		*sbulkparam ); 

/* Set the projection matrix; */
extern void fn_obt_projection_matrix		(	stu_bulk_param		*sbulkparam );

__global__ void kernel_obt_projection_matrix (double *projMat, int col, int nfold);

/* Generate the rotation matrix; */
extern void fn_obt_rotation_matrix			(	const char			*fname,
												stu_bulk_param		*sbulkparam );

/* Set the translation vector; */
extern void fn_obt_translation_vector		(	stu_bulk_param		*sbulkparam );

/* Calculate the products of rotateMat, projMat, and rcpBox; */
extern void fn_obt_rotateProjBox_matrix		(	stu_bulk_param		*sbulkparam );

/* Calculate the product of translVec, projMat, rcpBox; */
extern void fn_obt_translProjBox_vec		(	stu_bulk_param		*sbulkparam );

/* Read input parameters from disk file; */
extern void fn_stu_system_param_input		(	const char			*fname,
												stu_system_param	*ssysparam );
                                        
/* Copy data from stu_system_param to stu_bulk_param; */
extern void fn_param_copy_system_to_bulk	(	stu_system_param	*ssysparam,
												stu_bulk_param		*sbulkparam );

/* Save input parameters; */
extern void fn_param_save					(	stu_bulk_param		*sbulkparam1,
												stu_bulk_param		*sbulkparam2,
												stu_system_param	*ssysparam,
												const char			*key );

/* Save input parameters about bulk phases; */
extern void fn_stu_bulk_param_save			(	stu_bulk_param		*sbulkparam,
													FILE			*fp );

/* print input parameters about bulk phases; */
extern void fn_stu_bulk_param_print			(	stu_bulk_param		*sbulkparam );

/* print input parameters about interface system; */
extern void fn_stu_system_param_print		(	stu_system_param	*ssysparam );

/* save matrix for parameters; */
extern void fn_matrix_save					(	tvec<double>		src,
												FILE				*fp );

/* Adjust model parameters to match different models; */
extern void fn_adjust_system_model_param	(	stu_system_param	*ssysparam	);

/* Read 'com_projmat' from the parameter file; */
extern void fn_obt_com_projmat				( 	stu_system_param	*ssysparam,
												char				paraFile[FILELEN] );

/*----------------- In file: AuxInput.cpp -------------------*/

/*----------------- In file: StableBulkPhase.cpp -----------------*/

/* Update bulk phase to obtain the stable state; */
extern double fn_obt_stable_bulk_phase		(	stu_bulk_param		*sbulkparam );

/* Allocation memory for calculating stable bulk phase; */
extern void fn_bulk_memory_allocation		(	stu_bulk_param		*sbulkparam );

/* Get projection plane; i.e. R'PBk; */
extern void fn_get_bulk_projection_plane			(	stu_bulk_param		*sbulkparam );

/* Get Gsquare; i.e. |R'PBk|^2; based on 'fn_get_projection_plane'; */
extern void fn_get_bulk_Gsquare					(	stu_bulk_param		*sbulkparam );

__global__ void kernel_get_Gsquare 				( 	double  			*projPlane,
													double  			*Gsquare,
													int     			cplxDofs,
													int     			dimPhy );

/* Get the initial state of bulk phase; */
extern void	fn_get_init_bulk_phase				(	stu_bulk_param		*sbulkparam );


__global__ void kernel_get_init_bulk_phase  	( 	cufftDoubleComplex	*rhoCplx,
													cufftDoubleComplex	*initCoeff,
													int					*initIndex,
													int					*NCpt,
													int					cplxDofs,
													int					initNum,
													int 				dimCpt );

/* Update bulk phase and obtain the stable bulk phase; */
extern double fn_update_bulk_phase			(	stu_bulk_param		*sbulkparam,
												int					opt_iter );

/* Optimize the computational box; */
extern void fn_opt_rcpBox					(	stu_bulk_param		*sbulkparam );

extern void fn_hexBox_add 					(	tvec<double> 		rcpBox, 
												double 				dh );

__global__ void kernel_hexBox_add 			(	double 				*rcpBox, 
												double 				dh);

extern void fn_cuboidBox_add (tvec<double> rcpBox, double dh);

__global__ void kernel_cuboidBox_add (double *rcpBox, double dh);


/* Take translation in the bulk phase; */
extern void fn_translate_bulk_phase			(	stu_bulk_param		*sbulkparam );

/* Calculate Fourier coefficients with translational quantities:  rhoCplx*exp(i*translVal) */
__global__ void kernel_obt_translate_bulk 	( 	cufftDoubleComplex 	*rhoCplx,
												double		 		*translVal,
												int					cplxDofs );

/* Calculate the free energy of bulk phase; */
extern void fn_calc_bulk_energy				(	stu_bulk_param		*sbulkparam,
												tvec<double>		energy );

__global__ void kernel_get_DiffTerm 		(	cufftDoubleComplex	*DiffTermTmp,
												cufftDoubleComplex	*rhoCplx,
												double				*Gsquare,
												double 				*scale_val,
												int 				scale_num,
												int					cplxDofs );
__global__ void kernel_calc_bulk_energy 	(	double 				*energy,
												cufftDoubleComplex 	*DiffTerm, 
												cufftDoubleComplex 	*quadTerm, 
												cufftDoubleComplex 	*cubTerm,
												cufftDoubleComplex 	*quarTerm,
												double				model_xi,
												double				model_tau,
												double				model_gamma,
												double				model_kappa );

__global__ void kernel_update_bulk_phase	 (	cufftDoubleComplex 	*rhoCplx,
												cufftDoubleComplex 	*gradient,
												cufftDoubleComplex 	*quadTerm,
												cufftDoubleComplex 	*cubTerm,
												double				*Gsquare,
												double				*scale_val,
												double 				model_xi,
												double				model_tau,
												double				model_gamma,
												double				model_kappa,
												double 				stepSize,
												int					cplxDofs,
												int				 	scale_num );

/*----------------- In file: StableBulkPhase.cpp -----------------*/

/*----------------- In file: GenJacPoly.cpp -----------------*/
/* Obtain GJPs, higher derivation and inner product */
extern void fn_obt_system_gen_Jac_poly		(	stu_GJP_var			*sGJPv );

/* Allocation memory for calculating GJP */
extern void fn_GJP_memory_allocation		(	stu_GJP_var			*sGJPv );

/* Obtain Legendre nodes and weights */
extern void fn_obt_Leg_Gau_Lob				(	tvec<double>		x,
												tvec<double>		w,
												int					n );

/* The coefficient-sigma needed to calculate the initial value */
__global__ void kernel_obt_sigma 			(	double 				*sigma,
												int 				N );

/* Obtain the initial value of Newton method */
__global__ void kernel_obt_LGL_x0 			(	double 				*x0, 
												double 				*sigma, 
												int 				NN);

/* Assign a value to a particular position of the vector */
__global__ void kernel_PosiSetValue 		(	double 				*x, 
												int 				pos, 
												double 				value );

/* Obtain the Legendre polynomial and its first-order derivative; */
extern void fn_obt_first_deri_Leg_poly		(	tvec<double>		x,
												tvec<double>		y, 
												tvec<double>		dy, 
												int					n );


/* Obtain the Legendre polynomial and its first-order derivative; */
__global__ void kernel_obt_first_deri_Leg_poly (double 			*x, 
												double 			*y, 
												double 			*dy, 
												int 			n );


/* Obtain gradient of Newton method */
__global__ void kernel_obt_LGL_gradient 	(	double*			x0,
                                            	double*			y,
                                            	double*			dy,
                                            	double*			gradient,
                                            	int				N );

/* Obtain Legendre nodes and weights  */
__global__ void kernel_obt_LGL_point_and_weight(double 			*x,
												double 			*w,
												double 			*x0,
												double 			*y,
												int     		N );

/* Obtain generalized Jacobi polynomials */
extern void fn_obt_gen_Jac_poly				(	stu_GJP_var		*sGJPv,
												tvec<double>	dsJJ, 
												int				order );
/* Obtain classical Jacobi polynomials */
extern void fn_obt_Jac_poly					(	tvec<double>	x,
												tvec<double>	y, 
												double			jAlpha,
												double			jBeta );

/* Obtain classical Jacobi polynomials when GJP_degree N=1 */			
__global__ void kernel_obt_Jac_poly_1 		( 	double 			*y,
                                        		double 			*x,
                                        		double 			jAlpha,
                                        		double 			jBeta,
                                        		int 			xlen,
                                        		int 			col );

/* Obtain classical Jacobi polynomials when GJP_degree N>1 */		
__global__ void kernel_obt_Jac_poly_n 		( 	double 			*y,
                                        		double 			*x,
                                        		double 			jAlpha,
                                        		double 			jBeta,
                                        		int 			xlen,
                                        		int 			col );
/* Obtain generalized Jacobi polynomials */								
__global__ void kernel_obt_gen_Jac_poly 	( 	double 			*dsJJ,
                                          		double 			*dsJpoly,
                                          		double 			*x,
                                         		double 			x_range,
                                          		double 			jAlpha,
                                          		double 			jBeta,
                                          		int 			xlen, 
                                          		int 			nd,
                                          		int 			order );

/* Calculate the inner product of generalized Jacobi polynomials */
extern tCSRmat<double> fn_innSMat_gen_Jac_poly (stu_GJP_var		*sGJPv,
												tvec<double>	dsJJ, 
												int				order,
												double			TOL );
/* Remove small numbers to make them sparse */
__global__ void kernel_rm_small_num ( double *src, int len, double TOL);

/*----------------- In file: GenJacPoly.cu -----------------*/

/*----------------- In file: ProjFourGJP.cu ----------------*/
/* The bulk phase is projected to the GJP space */
extern void fn_project_Fourier_GJP 			(	stu_bulk_param		*sbulkparam,
												stu_system_param 	*ssysparam );

/* Allocate memory */
extern void fn_sbndv_memory_allocation		(	stu_bulk_param		*sbulkparam, 
												stu_GJP_var			*sGJPv );

/* Obtain the inhomogeneous boundary conditions */
extern void fn_obt_poly_homo_bnd			(	stu_bulk_param		*sbulkparam,
												stu_GJP_var			*sGJPv );


/* Obtain (i R_x PBk) */
__global__ void kernel_obt_RPBkCplx 		( 	cufftDoubleComplex 	*RPBkCplx, 
                                      			double				*projPlane,
                                      			int					cplxDofs,
                                      			int             	dimPhy );
												
/* Obtain exp(i R_x PBk * L) */
__global__ void kernel_obt_RPBkLCplx 		( 	cufftDoubleComplex 	*RPBkxCplx, 
                                       			double           	*projPlane,
                                       			double				L,
                                       			int               	cplxDofs,
                                       			int               	dimPhy );

/* Obtain exp(i R_x PBk * x), \hat{\phi}(x,k) = \hat{\phi}(k) * exp(i R_x PBk * x) */
__global__ void kernel_obt_RPBkxCplx 		( 	cufftDoubleComplex 	*RPBkxCplx, 
                                       			double            	*projPlane,
                                       			double            	*x,
                                       			int                  xlen,
                                       			int               	cplxDofs,
                                       			int               	dimPhy );

/* Coefficients C0-C3 for the 0 to 3 terms of the boundary conditions */
__global__ void kernel_obt_poly_bnd_coeff_LB 	( 	cufftDoubleComplex 	*C, 
												cufftDoubleComplex 	*f1,
												cufftDoubleComplex 	*f2,
												cufftDoubleComplex 	*f3,
												cufftDoubleComplex 	*f4,
												int                 cplxDofs,
												double              L,
												double              f1_coeff, 
												double              f2_coeff,
												double              f3_coeff,
												double              f4_coeff );


__global__ void kernel_obt_poly_bnd_coeff_LP ( cufftDoubleComplex *C, 
                                            cufftDoubleComplex *f0,
                                            cufftDoubleComplex *f1,
                                            cufftDoubleComplex *f2,
                                            cufftDoubleComplex *f3,
                                            cufftDoubleComplex *f4,
                                            cufftDoubleComplex *f5,
                                            cufftDoubleComplex *f6,
                                            cufftDoubleComplex *f7,
                                            int                 cplxDofs,
                                            double              L,
                                            double              f0_coeff, 
                                            double              f1_coeff,
                                            double              f2_coeff,
                                            double              f3_coeff,
                                            double              f4_coeff,
                                            double              f5_coeff,
                                            double              f6_coeff,
                                            double              f7_coeff );


/* Obtain the boundary conditions and their higher derivation */
__global__ void kernel_obt_bulk_dsbnd_LB 		( 	cufftDoubleComplex  *dsbnd,
												double              *x,
												cufftDoubleComplex  *C3,
												cufftDoubleComplex  *C2, 
												cufftDoubleComplex  *C1, 
												cufftDoubleComplex  *C0, 
												int                 xlen,
												int                 cplxDofs,
												int                 order );


__global__ void kernel_obt_bulk_dsbnd_LP ( cufftDoubleComplex  *dsbnd,
                                        double              *x,
                                        cufftDoubleComplex  *C7,
                                        cufftDoubleComplex  *C6, 
                                        cufftDoubleComplex  *C5, 
                                        cufftDoubleComplex  *C4, 
                                        cufftDoubleComplex  *C3,
                                        cufftDoubleComplex  *C2, 
                                        cufftDoubleComplex  *C1, 
                                        cufftDoubleComplex  *C0, 
                                        int                 xlen,
                                        int                 cplxDofs,
                                        int                 order );	

/* Project onto the GJP space */
extern void fn_project_GJP 					(	stu_bulk_param		*sbulkparam,
						    					stu_GJP_var		    *sGJPv );

/* Batch copy the non-zero elements of the CSR matrix, from double to cufftDoubleComplex; */
__global__ void kernel_batch_CSRmat_D2Z 	(   double              *innSMatd0JJ,
												cufftDoubleComplex  *innSMatd0JJ_batch,
												int                 nnz,
												int                 batchsize );

/*----------------- In file: ProjFourGJP.cu ----------------*/

/*----------------- In file: CommonRotateProjBoxMat.cpp -----------------*/
/* Obtain the common projection matrix */
extern int fn_obt_commom_rotateProjBoxMat 	(	stu_bulk_param		*sbulkparam1,
												stu_bulk_param		*sbulkparam2,
												stu_system_param	*ssysparam );

extern tmat<double> fn_matrix_connect		(	tmat<double>		xmat, 
												tmat<double>		ymat );

extern tmat<double> fn_matrix_rational_dependent (	tmat<double>	xymat,
													double			tol,
													int				int_reg);

extern void fn_obt_int_coeff 				(	int 				**intSpace, 
												int 				dim, 
												int 				N, 
												int 				cplxDofs );

extern void fn_opt_int_coeff 				(	int 				**intSpace, 
												int 				dim, 
												int 				N, 
												int 				cplxDofs );

extern int  fn_check_vector_rational_dependent (double 				*x,	
												double 				*y,	
												double 				*z,
												int					n,	
												double 				tol,	
												int	   				int_reg );

extern int  fn_check_number_rational_dependent (double 				x,
												double 				y,
												double 				tol,
												int	   				int_reg );

/*----------------- In file: CommonRotateProjBoxMat.cpp -----------------*/

/*----------------- In file: CommonFourGJP.cpp -----------------*/
/* The bulk phase is projected into the common space */
extern void fn_common_Fourier_GJP 			(	stu_bulk_param		*sbulkparam1,
								    			stu_bulk_param		*sbulkparam2,
								    			stu_system_param	*ssysparam );

/* The \tilde{P}k of common space */
extern void fn_get_system_projection_plane 	( 	stu_system_param	*ssysparam );

/* \hat{\phi}(x,k), d0bnd, d2bnd -- rerepresentation in common space */
extern void fn_total_re_represent_common 	(  	stu_bulk_param		*sbulkparam,
								   	        	stu_system_param	*ssysparam );

/* Common space allocate memory */
extern void fn_common_memory_alloc 			(	stu_bnd_var			*sbndv,
							 	        		stu_bnd_var	    	*sobjbndv,
												int					cplxReDofs,
												const char			*memType );

/* \hat{\phi}(x,k), d0bnd, d2bnd -- rerepresentation */
extern void fn_re_represent_common			(	stu_bulk_param		*sbulkparam,
												stu_system_param	*ssysparam,
												tvec<cufftDoubleComplex>	origBulk,
												tvec<cufftDoubleComplex>	reComBulk,
												const char			*saveStr );

/* Find the same position in projPlane and add the sum */
__global__ void kernel_re_represent_common (    cufftDoubleComplex	*origBulk,
												cufftDoubleComplex	*reComBulk,
												double				*bulk_projPlane,
												double				*sys_projPlane,
												int					cplxDofs,
												int					cplxReDofs,
												int					dimPhy,
												int					dimRePhy,
												int					nj,
												double 				tol );

/*----------------- In file: CommonFourGJP.cpp -----------------*/

/*----------------- In file: SysInitVal.cu  -----------------*/
/* Obtain the initial value of GB system */
extern void fn_system_initial_value 		(	stu_bulk_param		*sbulkparam1,
												stu_bulk_param		*sbulkparam2,
												stu_system_param	*ssysparam );

/* Connected Fourier coefficients: rhoCplx = (1-b(x))rhoCplx1 + b(x)rhoCplx2 */
extern void fn_connect_init_value 			(	stu_bulk_param		*sbulkparam1,
												stu_bulk_param		*sbulkparam2,
												stu_system_param	*ssysparam );


/* Connection boundary: d0bnd = (1-b(x))d0bnd1 + b(x)d0bnd2; d2bnd ... */
extern void fn_connect_rebnd  				(	stu_bnd_var			*srebndv1,
												stu_bnd_var			*srebndv2,
												stu_system_param	*ssysparam );

/* Free bulk phase memory */
extern void fn_total_bulk_memory_free		(	stu_bulk_param		*sbulkparam);

/* Calculate the connection function */
__global__ void kernel_obt_connect_func_d0 	(   cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen );

/* Calculate the first derivative of the connection function */
__global__ void kernel_obt_connect_func_d1 ( 	cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen );

/* Calculate the second derivative of the connection function */
__global__ void kernel_obt_connect_func_d2 ( 	cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen );

__global__ void kernel_obt_connect_func_d3 ( 	cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen );

__global__ void kernel_obt_connect_func_d4 ( 	cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen );

__global__ void kernel_obt_connect_func_d5 ( 	cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen );

__global__ void kernel_obt_connect_func_d6 ( 	cufftDoubleComplex 	*mask, 
												double				*x, 
												double				smooth, 
												double				initDist, 
												int				    sflag,
												int					xlen );	


/*----------------- In file: SysInitVal.cu  -----------------*/

/*----------------- In file: IterPrepare.cu  -----------------*/
/* Iterative preparation */
extern void fn_iter_prepare					(	stu_system_param	*ssysparam );

/* Get the Gsquare of the system: |Pk|^2 */
extern void fn_obt_system_Gsquare 			( 	stu_system_param		*ssysparam );

/* Get the Gsquare of the system: |Pk|^2 */
__global__ void kernel_obt_system_Gsquare 	( 	double  				*projPlane,
                                            	double  				*Gsquare,
												int     				cplxReDofs,
												int    					dimRePhy );

/* Obtain interaction gradient: term with Laplacian operators */
extern void fn_obt_interact_grad 			( 	stu_system_param		*ssysparam );


/* Diagonal tensor of CSR matrix: lmat = diag(Gsquare^order) Kronecker smat */
__global__ void kernel_tensor_diag_CSRmat 	( 	int						*s_IA, 
												int						*s_JA, 
												double					*s_val,
                                            	int						*l_IA, 
												int						*l_JA, 
												double					*l_val,
                                           	 	double					*Gsquare,
                                            	int 					row, 
												int 					col, 
												int 					nnz,
                                            	int 					batchsize, 
												int 					order);

__global__ void kernel_diag_CSRmat 			( 	int						* s_IA, 
												int						* s_JA,
												double					* s_val,
                                    			int						* l_IA, 
												int						* l_JA,
												double					* l_val,
                                    			int 					row, 
												int 					col, 
												int 					nnz,
                                    			int 					batchsize);

/* Obtain the gradient of the boundary of the interaction: term with Laplacian operators */
extern void fn_obt_interact_bnd_grad 		( 	stu_system_param		*ssysparam );

__global__ void kernel_obt_interact_bnd_grad_coeff ( 	cufftDoubleComplex *coeff0, 
														cufftDoubleComplex *coeff2, 
														cufftDoubleComplex *coeff4, 
														cufftDoubleComplex *coeff6,
														double *Gsquare, 
														int cplxDofs, 
														double coeffTmp0, 
														double coeffTmp1, 
														double coeffTmp2, 
														double q4 );


/* Cufft allocate memory */
extern void fn_system_cufft_memory_allocation ( stu_system_param		*ssysparam );

/* Calculate the integral average */
extern double fn_obt_mass					(	stu_system_param		*ssysparam,
												tvec<cufftDoubleComplex>	rhoJCplx,
												cufftDoubleComplex		*mass );

/* Obtain the first column of the matrix */
__global__ void kernel_obt_firstColumn 		( 	cufftDoubleComplex 		*mat, 
												cufftDoubleComplex 		*firstColumn, 
												int 					row, 
												int 					col );

/* To achieve the desired integral average, make the conservation of mass */
extern double fn_reach_mass					(	stu_system_param		*ssysparam,
												tvec<cufftDoubleComplex>	rhoJCplx,
												cufftDoubleComplex		*mass,
												double					desir_mass,
												double					TOL	);

/* Integral average plus ideal mass */
__global__ void kernel_mass_add_desir 		(	cufftDoubleComplex		*src, 
												double 					constant );

/* Adjust the Fourier coefficients to maintain mass conservation */
extern void fn_maintain_mass				(	stu_system_param		*ssysparam,
												tvec<cufftDoubleComplex>	rhoJCplx,
												cufftDoubleComplex		*mass );

/* Assign the vector to the first column of the matrix */
__global__ void kernel_tvec2MatFirstColumn ( 	cufftDoubleComplex 		*mat, 
												cufftDoubleComplex 		*firstColum, 
												int 					row, 
												int 					col );

/* Calculate the energy of the GB system */
extern void fn_calc_system_energy 			(  	stu_system_param 		*ssysparam,
												tvec<cufftDoubleComplex>	rhoJCplx,
												tvec<double> 			energy,
												bool 					withGrad );

/* Obtain the real part of the first column of the matrix */
__global__ void kernel_obt_firstColumn_D 	( 	cufftDoubleComplex 		*src, 
												double 					*rslt, 
												int 					rows, 
												int 					cols );		
/* Sum of two energies equals the total energy */
__global__ void kernel_obt_sys_energy 		( 	double 					*energy,
												double 					energy_1,
												double 					energy_2 );

__global__ void kernel_obt_rhoPotenCplx_coeff ( cufftDoubleComplex *coeff0, 
												cufftDoubleComplex *coeff2, 
												double 				*Gsquare, 
												double 				q2, 
												double 				coeffTmp, 
												int 				cplxReDofs );


/* Calculate the right end of the iteration: iter_rho_rhs, iter_entropy_rhs */
extern void fn_obt_iter_rhs 				(	stu_system_param		*ssysparam );

/* Calculate the right end of the BDF2 iteration: iter_rho_rhs, iter_entropy_rhs */
extern void fn_obt_iter_rhs_bdf 			(	stu_system_param		*ssysparam );

/* Calculate the rhoJCplx weighted difference between two adjacent steps: rhoJCplxDiff = (rhoJCplxNew - rhoJCplx) * d0JJ * w; */
extern void fn_diff_weight_rhoJCplx			(	stu_system_param			*ssysparam,
												tvec<cufftDoubleComplex>	rhoJCplxNew,
												tvec<cufftDoubleComplex> 	rhoJCplx,
												tvec<cufftDoubleComplex>	rhoJCplxDiff );

/* Calculate the gradient weighted difference between two adjacent steps: gradientDiff = (gradientNew - gradient) * w; */
extern void fn_diff_weight_gradient			(	stu_system_param			*ssysparam,
												tvec<cufftDoubleComplex>	gradientNew,
												tvec<cufftDoubleComplex>	gradient,
												tvec<cufftDoubleComplex>	gradientDiff );

extern void fn_cusolverSpZcsrlsvcholsvBatched ( tvec<cufftDoubleComplex>	iter_matrix_Z,
										tCSRmat<double>	iter_matrix,
										tvec<cufftDoubleComplex>	iter_rhs, 
										tvec<cufftDoubleComplex>	rhoJCplxNew,
										cusparseMatDescr_t 			descrA,
										cusolverSpHandle_t 		   cuSolverHandle,
										int							nd,
										int							cplxReDofs,
										int							diag_nnz );

/*----------------- In file: IterPrepare.cu  -----------------*/

/*----------------- In file: IterMethod.cu  -----------------*/
/* Choose iteration method */
extern void fn_choose_method				(	stu_system_param		*ssysparam );

/* Semi-implicit scheme (SIS) */
extern int fn_sis_method 					(	stu_system_param		*ssysparam,
												tvec<double>			energy );

/* Accelerated proximal gradient method (APG); */
extern int fn_apg_method 					(	stu_system_param		*ssysparam,
												tvec<double>			energy,
												double					tol );								

/* Backward differential formula method -2 order (BDF2) */
extern int fn_bdf_method 					(	stu_system_param		*ssysparam,
												tvec<double>			energy,
												int 					iterator );

/*----------------- In file: IterMethod.cu  -----------------*/


extern void fn_GB_perturbation 				( 	stu_system_param		*ssysparam );

__global__ void kernel_obt_transl_GB 		(  cufftDoubleComplex  		*rhoCplx,
												double              	*projPlane,
												double              	*x,
												double              	transl_start,
												double              	transl_end,
												double              	transl_max,
												int                 	xlen,
												int                 	cplxReDofs,
												int                 	dimRePhy );

/*----------------- In file: DisplayResults.cu  -----------------*/
void fn_disp_bulk_xUniform_density (stu_bulk_param		*sbulkparam, 
								    stu_system_param	*ssysparam);

void fn_disp_bulk_xLG_density (    stu_bulk_param		*sbulkparam, 
								    stu_system_param	*ssysparam );

__global__ void kernel_disp_bulk_xLG_dendity (   double *density,
                                                cufftDoubleComplex *rhoCplx,
                                                double             *projPlane,
                                                double              *x,
                                                double              *y,
                                                int                 xlen,
                                                int                 y_num,
                                                int                 cplxDofs,
                                                int                 dimPhy );

__global__ void kernel_disp_bulk_xLG_dendity (   double *density,
                                                cufftDoubleComplex *rhoCplx,
                                                double             *projPlane,
                                                double              *x,
                                                double              *y,
                                                double              *z,
                                                int                 xlen,
                                                int                 y_num,
                                                int                 z_num,
                                                int                 cplxDofs,
                                                int                 dimPhy );												


void fn_disp_bulk_GJP_density ( stu_bulk_param		*sbulkparam, 
								stu_system_param	*ssysparam);

__global__ void kernel_disp_bulk_GJP_dendity (   double *density,
                                                cufftDoubleComplex *rhoCplx,
                                                double             *projPlane,
                                                double              *y,
                                                int                 xlen,
                                                int                 y_num,
                                                int                 cplxDofs,
                                                int                 dimPhy );
												
__global__ void kernel_disp_bulk_GJP_dendity (   double *density,
                                                cufftDoubleComplex *rhoCplx,
                                                double             *projPlane,
                                                double              *y,
                                                double              *z,
                                                int                 xlen,
                                                int                 y_num,
                                                int                 z_num,
                                                int                 cplxDofs,
                                                int                 dimPhy );

/* Plot of bulk phase density in common space */
void fn_disp_bulk_common_density 			(	stu_bulk_param			*sbulkparam, 
												stu_system_param		*ssysparam );

/* Plot of GB system density */
extern void fn_disp_system_density			(	stu_system_param		*ssysparam,
												int						endName	);

extern void fn_disp_system_density_x0		(	stu_system_param		*ssysparam,
												int						endName	);

/* The y and z directions are uniformly dispersed */
__global__ void kernel_uniform_dispersion 	( 	double  				*src,
                                            	double  				start,
                                            	double  				range,
                                            	int     				len );

__global__ void kernel_disp_sys_dendity 	(   double *density,
												cufftDoubleComplex *rhoCplx,
												double             *projPlane,
												double              *y,
												double              *z,
												int                 xlen,
												int                 y_num,
												int                 z_num,
												int                 cplxDofs,
												int                 dimPhy );

__global__ void kernel_disp_sys_dendity 	(   double 				*density,
												cufftDoubleComplex *rhoCplx,
												double             *projPlane,
												double              *y,
												int                 xlen,
												int                 y_num,
												int                 cplxDofs,
												int                 dimPhy );												

__global__ void kernel_disp_sys_dendity_x0 	(   double *density,
												cufftDoubleComplex *rhoCplx,
												double             *projPlane,
												double              *y,
												double              *z,
												int                 xlen,
												int                 y_num,
												int                 z_num,
												int                 cplxDofs,
												int                 dimPhy );
/*----------------- In file: DisplayResults.cu  -----------------*/

/*----------------- In file: FftwToolkit.cpp -----------------*/
/* Obtain Fourier k in cpu; */
extern void fn_obt_kIndex					(	tvec<double>			indKspace,
												tvec<int>				NCpt );


/* Each line of "indKspace" is assigned a separate value */
__global__ void kernel_obt_kIndex           (   double	            	*indKspace, 
									            int		            	*NCpt,
									            int		            	cplxDofs,
									            int		            	dimCpt );

/* Calculation of convolution of pow('src', order) in cpu; */
extern void fn_convolution					(	tvec<cufftDoubleComplex>	src,
												tvec<cufftDoubleComplex>	orig, 
												stu_cufft_var				*sfftv,
												int							order);
												
__global__ void kernel_rearrange (cufftDoubleComplex* input, cufftDoubleComplex* output, int n1, int n2, int n3);

extern void fn_fft_rhoJCplx_to_Real			(	tvec<cufftDoubleComplex>	rhoJCplx,
												tvec<double>				rhoReal, 
												stu_system_param			*ssysparam );

extern void fn_fft_rhoReal_to_JCplx			(	tvec<double>				rhoReal,
												tvec<cufftDoubleComplex>	rhoJCplx, 
												stu_system_param            *ssysparam );

extern void fn_fftMany_R2C 					( 	tvec<double>				rhoReal,
												tvec<cufftDoubleComplex>	rhoCplx, 
												stu_system_param			*ssysparam );

extern void fn_ifftMany_C2R 					( 	tvec<cufftDoubleComplex>	rhoCplx, 
												tvec<double>				rhoReal,
												stu_system_param			*ssysparam );
												
/*----------------- In file: FftwToolkit.cpp -----------------*/

/*----------------- In file: BasicOperators.cpp -----------------*/
/* Maximal absolute value of <double> vector in cpu; */
extern double normRealInfty 				( 	double 						*src,
		 										int 						n );

/* Maximal absolute value of an integer matrix; */
extern int fn_max_abs 						( 	int 						**src, 
												int 						row, 
												int 						col );

/* Define the sort rule; */
extern bool fn_compare 						(	stu_sort 					a, 
												stu_sort 					b );

/* Set zero of a 'tvec' vector; */
extern void fn_tvec_setZero_complex_c		(	tvec<cufftDoubleComplex>	src );

/* print matrix for parameters; */
extern void fn_matrix_print					(	tvec<double>				src );

/* Set zero for a complex value; */
extern void fn_complex_setZero				(	fftw_complex				rslt );

/* Maximal absolute value of a complex 'tvec' vector; */
extern double fn_tvec_maxAbs_complex		(	tvec<fftw_complex>			src );

/* The absolute value for a complex value; */
extern double fn_complex_abs				(	fftw_complex				src );

/* The multiplying result of a complex 'tvec' vector and a double value; */
extern void fn_tvec_constMultiply_complex	(	tvec<fftw_complex>			src,
												double						a );

/* GPU */
/* Maximal absolute value of <double> vector in gpu;*/
extern double fn_Dtvec_max 					( 	tvec<double> 				src );

/* Reduce to the maximum value */
__global__ void kernel_reduceMaxD 			( 	double 						*idata, 
												int 						n );

/* Maximal absolute value of a complex vector in gpu; */
extern double fn_Ztvec_maxAbs 				( 	tvec<cufftDoubleComplex> 	src );

/* Absolute value of a complex vector */
__global__ void kernel_obt_Ztvec_abs 		( 	cufftDoubleComplex 			*src,
												double						*srcAbs,
												int							len );

/* Integer vector assignment */
extern void fn_Itvec_setValue 				( 	tvec<int> 					src, 
												int 						value );

__global__ void kernel_Itvec_setValue 		(	int 						*src,
												int							len,
												int							value );

/* Double vector assignment */					
extern void fn_Dtvec_setValue 				( 	tvec<double> 				src, 
												double 						value );

__global__ void kernel_Dtvec_setValue 		(	double 						*src,
												int							len,
												double						value );

__global__ void kernel_Dtvec_setValue_Pos 	(	double 						*src, 
												int 						pos, 
												double 						value);


extern void fn_Dtvec_setDiagValue 			(	tvec<double> 				src, 
												double 						value);

__global__ void kernel_Dtvec_setDiagValue 	(	double 						*src, 
												int 						col, 
												double 						value);

extern void fn_Dtvec_addDiagValue 			(	tvec<double> 				src, 
												double 						value);

__global__ void kernel_Dtvec_addDiagValue 	(	double 						*src, 
												int 						col, 
												double 						value);

/* A double vector to the n power: rslt = pow(src,n); */
extern void fn_Dtvec_order 					( 	tvec<double> 				src, 
												tvec<double> 				rslt, 
												int 						order );

__global__ void kernel_Dtvec_order 			(	double 						*src,
												double						*rslt,
												int							len,
												int							order );

/* A complex vector to the n power: rslt = pow(src,n); */
extern void fn_Ztvec_order 					( 	tvec<cufftDoubleComplex> 	src, 
												tvec<cufftDoubleComplex> 	rslt, 
												int 						order );

__global__ void kernel_Ztvec_order 			(	cufftDoubleComplex 			*src,
												cufftDoubleComplex			*rslt,
												int							len,
												int							order );

/* Complex vector assignment */
extern void fn_Ztvec_setValue 				( 	tvec<cufftDoubleComplex> 	src, 
												double 						real, 
												double 						imag );

__global__ void kernel_Ztvec_setValue 		(	cufftDoubleComplex 			*src,
												int							len,
												double						real,
												double						imag );

__global__ void kernel_Ztvec_copy 			( 	cufftDoubleComplex 			*rslt, 
												cufftDoubleComplex 			*src,
												int							start_ind,
												int	 						len);

/* Sum of complex vectors: rslt = coeff1*src1 + coeff2*src2 */
__global__ void kernel_Ztvec_add 			( 	cufftDoubleComplex 			*rslt, 
												cufftDoubleComplex 			*src1, 
												cufftDoubleComplex 			*src2,
												int	 						len,
												double						coeff1,
												double						coeff2 );

__global__ void kernel_Ztvec_add 			( 	cufftDoubleComplex 			*rslt, 
												cufftDoubleComplex 			*src1, 
												cufftDoubleComplex 			*src2,
												int							start_ind,
												int	 						len,
												double						coeff1,
												double						coeff2 );

/* Calculate the modulus of a complex number; */
extern double fn_obt_complex_abs 			( 	cufftDoubleComplex 			*src );

__global__ void kernel_obt_complex_abs 		( 	cufftDoubleComplex 			*src, 
												double 						*rslt );

/* Complex vectors divide by position points; */
__global__ void kernel_complex_divide 		( 	cufftDoubleComplex 			*F1,
												cufftDoubleComplex 			*F2, 
												cufftDoubleComplex 			*rslt );

/* 2D <double> cpu matrix pulled into 1D vector by rows and copied to gpu */
extern void fn_2DcpuD_to_1DgpuD 			( 	tmat<double> 				src_2D_h, 
												tvec<double> 				src_1D_g );

/* Vector double to complex */
extern void fn_tvec_D2Z 					( 	tvec<double> 				src, 
												tvec<cufftDoubleComplex> 	rslt );

__global__ void kernel_tvec_D2Z 			(	double 						*src,
												cufftDoubleComplex 			*rslt,
												int							len );

extern void fn_tvec_Z2D 					( 	tvec<cufftDoubleComplex> 	src, 
												tvec<double> 				rslt  );

__global__ void kernel_tvec_Z2D 			(	cufftDoubleComplex 			*src,
												double 						*rslt,
												int							len );	

/* Save double vector */
extern void fn_Dtvec_save 					( 	tvec<double> 				src_g, 
												const char 					*saveStr );

/* Save complex vector */
extern void fn_Ztvec_save 					( 	tvec<cufftDoubleComplex> 	src_g, 
												const char 					*saveStr );

extern void fn_Dtmat_save 					( tvec<double> src_g, const char *saveStr );

/* Save double CSR matrix */
extern void fn_DtCSRmat_save 				( 	tCSRmat<double> 			src, 
												const char 					*saveStr );

__global__ void kernel_CSRmat_add 			( 	int *src_IA, 	int *src_JA, 	double *src_val,
												int *rslt_IA, 	int *rslt_JA, 	double *rslt_val,
												double alpha, 	double beta, 	int num_rows );

/* Read double vector */
extern tvec<double> fn_tvec_read_double ( char filename[] );

/* Read complex vector */
extern tvec<cufftDoubleComplex> fn_tvec_read_complex ( char filename[] );
						
/*----------------- In file: BasicOperators.cpp -----------------*/

/*----------------- In file: DualBox.cpp -----------------*/
/* Obtain dual box; */
extern void obtDualBox 						( 	tvec<double>				dBox, 
												tvec<double>				rBox );

__global__ void kernel_DualBox_1D (double *dBox, double *rBox, int dim);

__global__ void kernel_DualBox_2D (double *dBox, double *rBox, int dim);

__global__ void kernel_DualBox_3D (double *dBox, double *rBox, int dim);

/*----------------- In file: DualBox.cpp -----------------*/

/*----------------- In file: MemFree.cpp -----------------*/
/* Free bulk phase memory */
extern void fn_bulk_memory_free				(	stu_bulk_param				*sbulkparam,
												const char					*memType );

/* Free boundary memory */
extern void fn_bnd_memory_free		   		(	stu_bnd_var					*sbndv,
									        	const char					*memType );

/* Free GJP memory */
extern void fn_GJP_memory_free 				( 	stu_GJP_var					*sGJPv );

/* Free GB system memory */
extern void fn_system_memory_free	 		( 	stu_system_param			*ssysparam );

/*----------------- In file: MemFree.cpp -----------------*/


#endif
