import math as m

MAX_REGISTERS = 2**16
MAX_SHAREDMEM = 48 * 1024 * 8 #En bits
MAX_SHAREDMEM_MAX = 100 * 1024 * 8
MAX_THREADS_ACTIVE = 1536
MAX_BLOCKS = 32
MAX_WRAPS = 48
REGISTERS_GRANULARITY = 8

class Kernel:
    def __init__(
                self, 
                registersPerThread:   int, 
                sharedMemoryPerBlock: int, 
                threadLaunch:         list[int],
                blockLaunch:          list[int]
            ) -> None:

        self.registersPerThread: int = registersPerThread
        self.sharedMemory: int       = sharedMemoryPerBlock
        self.threadLaunch: list[int] = threadLaunch
        self.blockLaunch: list[int]  = blockLaunch

        self.blocks: int  = self.blockLaunch[0] * self.blockLaunch[1] * self.blockLaunch[2]
        self.threads: int = self.threadLaunch[0] * self.threadLaunch[1] * self.threadLaunch[2]
        self.wrap: int    = m.ceil( self.threads / 32 )

def calculateOccupancy(krnl: Kernel, statistics: bool = False) -> tuple[float, float]:

    registers = m.ceil(krnl.registersPerThread / REGISTERS_GRANULARITY) * REGISTERS_GRANULARITY
    blocks_registers: int = MAX_REGISTERS // (registers * krnl.threads)
    
    blocks_sharedMem_normal: int = MAX_SHAREDMEM // krnl.sharedMemory
    
    blocks_sharedMem_max = MAX_SHAREDMEM_MAX // krnl.sharedMemory

    blocks_wraps: int = min(MAX_WRAPS, krnl.wrap * krnl.blocks) // krnl.wrap 

    blocks_blocks: int = min(MAX_BLOCKS, krnl.blocks)

    characteristics: dict[str, int] = {
        "registers": blocks_registers, 
        "shared memory": blocks_sharedMem_normal, 
        "shared memory 2": blocks_sharedMem_max,
        "wraps": blocks_wraps, 
        "blocks": blocks_blocks
    }

    if statistics:
        print("\n")
        for a, b in characteristics.items():
            print(f"{a} -> {b}")

    blocks_per_SM: int = min(
        blocks_blocks,
        blocks_registers,
        blocks_sharedMem_normal,
        blocks_wraps
    )

    blocks_per_SM_2: int = min(
        blocks_blocks,
        blocks_registers,
        blocks_sharedMem_max,
        blocks_wraps
    )

    print("\n")
    for key, value in characteristics.items():

        if blocks_per_SM == value:
            print("Valor limitante sin ampliar shared memory                    -> ", key)
            print("Maximum number of blocks per SM                              -> ", blocks_per_SM, "\n")

        if blocks_per_SM_2 == value:
            print("Valor limitante con shared memory ampliada                   -> ", key)
            print("Maximum number of blocks per SM with augmented shared memory -> ", blocks_per_SM_2, "\n")

    occupancy1 = blocks_per_SM * krnl.wrap / MAX_WRAPS  
    occupancy2 = blocks_per_SM_2 * krnl.wrap / MAX_WRAPS            
    
    return occupancy1, occupancy2

def main() -> None:

    bitesA = 16 * 32 * 40
    bitesB = 16 * 32 * 40
    bitesC = 32 * 32 * 40

    krnl = Kernel(
        #Data from ncu --section LaunchStats --section Occupancy ./mat_mul.exe 
        registersPerThread=36,
        sharedMemoryPerBlock=bitesA + bitesB,
        threadLaunch=[32, 4, 1],
        blockLaunch=[32, 32, 1]
    )

    statistics: bool = input("Do you want detailed results (yes/no) -> ").upper() == "YES"

    occupancy1, occupancy2 = calculateOccupancy(krnl, statistics=statistics)

    print(
        f"Occupancy without extended shared memory -> {occupancy1 * 100}%",
        f"\nOccupancy with augmented shared memory -> {occupancy2 * 100}%"
    )

if __name__ == "__main__":
    main()