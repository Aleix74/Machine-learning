import argparse
import sys

# Import the main functions from your files
import ConfigurationA
import ConfigurationB
import ConfigurationC
import ConfigurationD

def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 ResNet Experiment Launcher")
    parser.add_argument(
        '--run', 
        type=str, 
        choices=['A', 'B', 'C', 'D', 'ALL'], 
        required=True,
        help="Choose which configuration to execute: A, B, C, D, or ALL"
    )

    args = parser.parse_args()

    if args.run == 'A':
        print("\n--- Executing Configuration A (Baseline) ---")
        ConfigurationA.main()
        
    elif args.run == 'B':
        print("\n--- Executing Configuration B (Baseline + AMP) ---")
        ConfigurationB.main()
        
    elif args.run == 'C':
        print("\n--- Executing Configuration C (ResNet-D + AMP) ---")
        ConfigurationC.main()
        
    elif args.run == 'D':
        print("\n--- Executing Configuration D (Optimized + Scheduler) ---")
        ConfigurationD.main()
        
    elif args.run == 'ALL':
        print("\n--- Running ALL Experiments Sequentially ---")
        ConfigurationA.main()
        ConfigurationB.main()
        ConfigurationC.main()
        ConfigurationD.main()
        print("\nAll experiments completed successfully.")

if __name__ == '__main__':
    main()
