{-# LANGUAGE GADTs               #-}
{-# LANGUAGE OverloadedStrings   #-}
{-# LANGUAGE PatternGuards       #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TemplateHaskell     #-}
{-# LANGUAGE TypeApplications    #-}
{-# LANGUAGE TypeFamilies        #-}
{-# LANGUAGE TypeOperators       #-}
-- |
-- Module      : Data.Array.Accelerate.Math.FFT.LLVM.Native
-- Copyright   : [2017..2020] The Accelerate Team
-- License     : BSD3
--
-- Maintainer  : Trevor L. McDonell <trevor.mcdonell@gmail.com>
-- Stability   : experimental
-- Portability : non-portable (GHC extensions)
--

module Data.Array.Accelerate.Math.FFT.LLVM.Native (

  fftMany,
  fft1D,
  fft2D,
  fft3D,

) where

import Data.Array.Accelerate.Math.FFT.Mode
import Data.Array.Accelerate.Math.FFT.Type
import Data.Array.Accelerate.Math.FFT.LLVM.Native.Kernels

import Data.Array.Accelerate.AST.Operation
import Data.Array.Accelerate.Representation.Array
import Data.Array.Accelerate.Representation.Shape
import Data.Array.Accelerate.Representation.Type
import Data.Array.Accelerate.Type

import Data.Primitive.Vec
import Language.Haskell.TH                                          ( CodeQ )

import Data.Array.Accelerate.LLVM.Native.Foreign
import Data.Array.Accelerate.LLVM.Native.Operation

import Prelude                                                      as P

fftMany :: Mode -> NumericR e -> ForeignAcc (Array DIM2 (Vec2 e) -> Array DIM2 (Vec2 e))
fftMany mode eR = case eR of
  NumericRfloat32 -> mkForeignFft "many" mode dim2 eR kernelManyFloat  [|| kernelManyFloat ||]
  NumericRfloat64 -> mkForeignFft "many" mode dim2 eR kernelManyDouble [|| kernelManyDouble ||]

fft1D :: Mode -> NumericR e -> ForeignAcc (Array DIM1 (Vec2 e) -> Array DIM1 (Vec2 e))
fft1D mode eR = case eR of
  NumericRfloat32 -> mkForeignFft "dim1" mode dim1 eR kernelDim1Float  [|| kernelDim1Float ||]
  NumericRfloat64 -> mkForeignFft "dim1" mode dim1 eR kernelDim1Double [|| kernelDim1Double ||]

fft2D :: Mode -> NumericR e -> ForeignAcc (Array DIM2 (Vec2 e) -> Array DIM2 (Vec2 e))
fft2D mode eR = case eR of
  NumericRfloat32 -> mkForeignFft "dim2" mode dim2 eR kernelDim2Float  [|| kernelDim2Float ||]
  NumericRfloat64 -> mkForeignFft "dim2" mode dim2 eR kernelDim2Double [|| kernelDim2Double ||]

fft3D :: Mode -> NumericR e -> ForeignAcc (Array DIM3 (Vec2 e) -> Array DIM3 (Vec2 e))
fft3D mode eR = case eR of
  NumericRfloat32 -> mkForeignFft "dim3" mode dim3 eR kernelDim3Float  [|| kernelDim3Float ||]
  NumericRfloat64 -> mkForeignFft "dim3" mode dim3 eR kernelDim3Double [|| kernelDim3Double ||]

mkForeignFft :: forall sh e. String -> Mode -> ShapeR sh -> NumericR e -> Kernel sh e -> CodeQ (Kernel sh e) -> ForeignAcc (Array sh (Vec2 e) -> Array sh (Vec2 e))
mkForeignFft dimName mode shr eR kernel kernelQ =
  ForeignAcc name $ foreignCallMaplikeWithConst
    -- Sign
    (TupRsingle scalarTypeInt) (signOfMode mode)
    -- Types of input and output arrays
    shr (TupRsingle tp) (TupRsingle tp)
    -- Operation we want to call
    NonFusibleR $ NForeign name True kernelMem kernel kernelQ
  where
    name = "fft_" ++ dimName ++ "_" ++ nameNum
    nameNum = case eR of
      NumericRfloat32 -> "float"
      NumericRfloat64 -> "double"

    tp :: ScalarType (Vec2 e)
    tp = VectorScalarType $ VectorType 2 $ case eR of
      NumericRfloat32 -> singleType
      NumericRfloat64 -> singleType
    
    -- Size of kernel memory. In kernel memory, we store a fftw_plan.
    -- This is an opaque pointer, thus 8 bytes on 64-bit systems
    kernelMem = 8
