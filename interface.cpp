#include "Head.h"
#include "Data.h"
#include "DataOperators.h"
#include "Mytimer.h"
#include "Functs.h"

int main(int argc, char* argv[])
{
	printf("\n\n ====================================   START PROGRAM  ======================================\n");
	pid_t pid = getpid();	// getpid: self; getppid: parent; getpgid: group;
	printf("\t\t program PID : %d\n\n", pid);

	/* reset the CUDA device and release all resources associated with it; */
	// checkCudaErrors( cudaDeviceReset() );

	/* wait for all preceding CUDA tasks to complete; */
	checkCudaErrors( cudaDeviceSynchronize() );

	/* initialize and start the timer to measure execution time; */
	mytimer_t timer;
	timer.reset();
	timer.start();

	/* the flag of parameters; */
	if ( argc == 1 )
	{
		strcpy(paraDir, "test");	// default folder for parameters;
		para_flag = "0";			// default parameters;
	}
	else if ( argc == 2 )
	{
		strcpy(paraDir, "test");	// default folder for parameters;
		para_flag = argv[1];
	}
	else
	{
		strcpy(paraDir, argv[1]);
		para_flag = argv[2];
	}

	// bool paramGenerate = true;	// true for generating parameter files in batches;
	bool paramGenerate = false;		// flase for turning off the function;

	/* generate parameter files in batches; */
	if ( paramGenerate )
	{
		fn_param_batch ( );
		return 0;
	}

	/* obtain 'main_type'; */
	fn_obt_main_type ( );

	/* different functions; */
	if		( strcmp( main_type, "stable_system" ) == 0 ) // stable interface system;
	{
		fn_main_stable_interface ( );
	}
	else
	{
		printf("Error 'main_type': %s.\n", main_type);
	}

	/* wait for all preceding CUDA tasks to complete; */
	checkCudaErrors( cudaDeviceSynchronize() );

	/* pause the timer to stop measuring execution time; */
	timer.pause();
	printf("\n\n\n\t\t time cost of program : %f seconds\n", timer.get_current_time());
	printf("\n\n ======================================   END PROGRAM  ======================================\n\n");

	/* reset the CUDA device and release all resources associated with it; */
	// checkCudaErrors( cudaDeviceReset() );
	return 0;
}
