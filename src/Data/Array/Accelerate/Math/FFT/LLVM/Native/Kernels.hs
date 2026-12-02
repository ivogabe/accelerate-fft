-- |
-- Module      : Data.Array.Accelerate.Math.FFT.LLVM.Native.Kernels
-- Copyright   : [2017..2020] The Accelerate Team
-- License     : BSD3
--
-- Maintainer  : Trevor L. McDonell <trevor.mcdonell@gmail.com>
-- Stability   : experimental
-- Portability : non-portable (GHC extensions)
--

module Data.Array.Accelerate.Math.FFT.LLVM.Native.Kernels (
  Kernel,
  kernelDim1Double,
  kernelDim1Float,
  kernelDim2Double,
  kernelDim2Float,
  kernelDim3Double,
  kernelDim3Float,
  kernelManyDouble,
  kernelManyFloat,
) where

import Data.Array.Accelerate.AST.Operation
import Data.Array.Accelerate.Representation.Shape
import Data.Array.Accelerate.LLVM.Native.Operation

import Data.Primitive.Vec

type Kernel sh e = ForeignAfun (Var' Int -> In sh (Vec2 e) -> Out sh (Vec2 e) -> ())
foreign import ccall unsafe "&accelerate_fft_dim1_double" kernelDim1Double :: Kernel DIM1 Double
foreign import ccall unsafe "&accelerate_fft_dim1_float"  kernelDim1Float  :: Kernel DIM1 Float
foreign import ccall unsafe "&accelerate_fft_dim2_double" kernelDim2Double :: Kernel DIM2 Double
foreign import ccall unsafe "&accelerate_fft_dim2_float"  kernelDim2Float  :: Kernel DIM2 Float
foreign import ccall unsafe "&accelerate_fft_dim3_double" kernelDim3Double :: Kernel DIM3 Double
foreign import ccall unsafe "&accelerate_fft_dim3_float"  kernelDim3Float  :: Kernel DIM3 Float
foreign import ccall unsafe "&accelerate_fft_many_double" kernelManyDouble :: Kernel DIM2 Double
foreign import ccall unsafe "&accelerate_fft_many_float"  kernelManyFloat  :: Kernel DIM2 Float
