/*! \file	MainCollect.cpp
 *
 *  \brief	Collection of main code to realize different functions;
 *
 */

#include "Head.h"
#include "Data.h"
#include "DataOperators.h"
#include "Mytimer.h"
#include "Functs.h"


/*---------------------------------*/
/*--       Main Functions        --*/
/*---------------------------------*/

/**
 * \brief	Calculation of the stable interface structure;
 */
void fn_main_stable_interface	( )
{
	/* introduce structure bodies; */
	stu_bulk_param sbulkparam1Type;
	stu_bulk_param *sbulkparam1 = &sbulkparam1Type;
	stu_bulk_param sbulkparam2Type;
	stu_bulk_param *sbulkparam2 = &sbulkparam2Type;
    stu_system_param ssysparamType;
	stu_system_param *ssysparam = &ssysparamType;

	/* true: save;	false: not save; */
	sbulkparam1->isSave	 = true;
	sbulkparam2->isSave	 = true;
	ssysparam->isSave	 = true;

    /* input and save parameters; */
	fn_param_input ( sbulkparam1, sbulkparam2, ssysparam );

	/* obtain the stable bulk phases; */
	double hamilton1 = fn_obt_stable_bulk_phase ( sbulkparam1 );
	double hamilton2 = fn_obt_stable_bulk_phase ( sbulkparam2 );
	
	/* update 'x_range'; */
	if ( strcmp ( ssysparam->x_range_type, "direct" ) == 0 )
	{
		printf("x_range_type = %s.\n", ssysparam->x_range_type);
	}
	else if ( strcmp ( ssysparam->x_range_type, "cubePlane" ) == 0 )
	{
		double angle = fabs ( sbulkparam1->rotate_angle_c.val[2] ) / 180.0 * PI;
		double tmp1 = 3.0*sin(angle) + 2.0*sqrt(2.0)*cos(angle);
		// double tmp1 = 1.0;
		// double tmp1 = 3.0*sin(angle) + 3.0*cos(angle);
		double dirBox;
		checkCudaErrors( cudaMemcpy(&dirBox, sbulkparam1->dirBox.val, sizeof(double)*1, cudaMemcpyDeviceToHost) );
		tmp1 *= dirBox;
		ssysparam->x_range *= tmp1;
	}
	else
	{
		printf("Error x_range_type %s.\n", ssysparam->x_range_type);
	}
	ssysparam->sGJPv->x_range = ssysparam->x_range;

	/* prepare general Jacobi polynomials; */
	fn_obt_system_gen_Jac_poly ( ssysparam->sGJPv );

	/* project rhoCplx to the space of GJPs; */
	fn_project_Fourier_GJP ( sbulkparam1, ssysparam );
	fn_project_Fourier_GJP ( sbulkparam2, ssysparam );

	/* obtain the common 'rotateProjBoxMat'; */
	int status = fn_obt_commom_rotateProjBoxMat ( sbulkparam1, sbulkparam2, ssysparam );
	if ( status != 0 )
		return;
	
	/* save parameters (optimal computational box); */
	fn_param_save ( sbulkparam1, sbulkparam2, ssysparam, "opt" );

	/* to a common space; */
	fn_common_Fourier_GJP   ( sbulkparam1, sbulkparam2, ssysparam );
	
	/* connect two bulk phases to construct initial value; */
	fn_system_initial_value ( sbulkparam1, sbulkparam2, ssysparam	);

	/* iteration preparation; */
	fn_iter_prepare	( ssysparam );

	/* iteration by numerical methods; */
	fn_choose_method ( ssysparam );

	/* memory free about the interface system; */
	fn_GJP_memory_free	  ( ssysparam->sGJPv );
	fn_bnd_memory_free	  ( ssysparam->scbndv, "part" );
	fn_system_memory_free ( ssysparam );
}


/**
 * \brief	Generate parameter files in batches;
 */
void fn_param_batch ( )
{
	/* the path of parameter file; */
	printf(" <========== Generate parameter files in batches ==========> \n\n");
	char inFile[FILELEN], outFile[FILELEN];
	sprintf(inFile, "./para/%s/input%s.dat", paraDir, para_flag);
	printf("inFile: %s.\n", inFile);

	for ( int theta = 0; theta <= 2; theta++ )
	{

		sprintf(outFile, "./para/%s/input%d%s.dat", paraDir, theta, "copy");
		printf("outFile: %s.\n", outFile);

		/* what needs to be modified; */
		int mLine0 = 54;
		char mContent0[1024];
		sprintf(mContent0, "bulk1_rotate_angle  = 0.0  -45.0  -%d", theta);
		int mLine1 = 91;
		char mContent1[1024];
		sprintf(mContent1, "bulk2_rotate_angle  = 0.0  -45.0  %d", theta);
		int mLine2 = 144;
		char mContent2[1024];
		sprintf(mContent2, "x_range_type        = cubePlane%d", 1);

		/* read data from "inFile" and write data into "outFile"; */
		ifstream in;
		in.open(inFile);
		char line[1024] = {'\0'};
		int i = 0;
		string tempStr;
		while ( in.getline(line, sizeof(line)) )
		{
			i++;
			if ( i == mLine0 )
			{
				tempStr += charToStr(mContent0);
			}
			else if ( i == mLine1 )
			{
				tempStr += charToStr(mContent1);
			}
			else if ( i == mLine2 )
			{
				tempStr += charToStr(mContent2);
			}
			else
			{
				tempStr += charToStr(line);
			}
			tempStr += '\n';
		}
		in.close();

		/* write data into "outFile"; */
		ofstream out;
		out.open(outFile);
		out.flush();
		out << tempStr;
		out.close();
	}
}


/**
 * \brief	char to str;
 */
string charToStr ( char *contentChar )
{
	string tempStr;
	for ( int i=0; contentChar[i]!='\0'; i++ )
	{
		tempStr += contentChar[i];
	}
	return tempStr;
}

