{-# LANGUAGE FlexibleContexts    #-}
{-# LANGUAGE GADTs               #-}
{-# LANGUAGE PatternGuards       #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TupleSections       #-}
{-# LANGUAGE TypeApplications    #-}
{-# LANGUAGE TypeOperators       #-}
{-# LANGUAGE ViewPatterns        #-}
-- |
-- Module      : Data.Array.Accelerate.Math.FFT.LLVM.PTX
-- Copyright   : [2017..2020] The Accelerate Team
-- License     : BSD3
--
-- Maintainer  : Trevor L. McDonell <trevor.mcdonell@gmail.com>
-- Stability   : experimental
-- Portability : non-portable (GHC extensions)
--

module Data.Array.Accelerate.Math.FFT.LLVM.PTX (

  fftMany,
  fft1D,
  fft2D,
  fft3D,

) where

import Data.Array.Accelerate.Math.FFT.Mode
import Data.Array.Accelerate.Math.FFT.Type

import Data.Array.Accelerate.AST.Operation
import Data.Array.Accelerate.AST.Kernel
import Data.Array.Accelerate.Representation.Array
import Data.Array.Accelerate.Representation.Shape
import Data.Array.Accelerate.Representation.Type
import Data.Array.Accelerate.Type

import Data.Primitive.Vec

import Data.Array.Accelerate.LLVM.PTX.Foreign
import Data.Array.Accelerate.LLVM.PTX.Operation

import Foreign.CUDA.Ptr                                             ( DevicePtr(..) )
import qualified Foreign.CUDA.Driver.Stream                         as CUDA

fftMany :: Mode -> NumericR e -> ForeignAcc (Array DIM2 (Vec2 e) -> Array DIM2 (Vec2 e))
fftMany mode eR = mkForeignFft "many" mode dim2 eR $
  \stream (((((((), n1), n2), input), _), _), output) ->
    planMany (isDouble eR) sign (fromIntegral n1) (fromIntegral n2)
      >>= execute eR stream input output sign
  where sign = signOfMode mode

fft1D :: Mode -> NumericR e -> ForeignAcc (Array DIM1 (Vec2 e) -> Array DIM1 (Vec2 e))
fft1D mode eR = mkForeignFft "dim1" mode dim1 eR $
  \stream (((((), n), input), _), output) ->
    planMany (isDouble eR) sign 1 (fromIntegral n)
      >>= execute eR stream input output sign
  where sign = signOfMode mode

fft2D :: Mode -> NumericR e -> ForeignAcc (Array DIM2 (Vec2 e) -> Array DIM2 (Vec2 e))
fft2D mode eR = mkForeignFft "dim2" mode dim2 eR $
  \stream (((((((), n1), n2), input), _), _), output) ->
    planDim2 (isDouble eR) sign (fromIntegral n1) (fromIntegral n2)
      >>= execute eR stream input output sign
  where sign = signOfMode mode

fft3D :: Mode -> NumericR e -> ForeignAcc (Array DIM3 (Vec2 e) -> Array DIM3 (Vec2 e))
fft3D mode eR = mkForeignFft "dim3" mode dim3 eR $
  \stream ((((((((((), n1), n2), n3)), input), _), _), _), output) ->
    planDim3 (isDouble eR) sign (fromIntegral n1) (fromIntegral n2) (fromIntegral n3)
      >>= execute eR stream input output sign
  where sign = signOfMode mode

mkForeignFft :: forall sh e. String -> Mode -> ShapeR sh -> NumericR e -> Kernel sh e -> ForeignAcc (Array sh (Vec2 e) -> Array sh (Vec2 e))
mkForeignFft dimName mode shr eR kernel =
  ForeignAcc name $ foreignCallMaplike
    -- Types of input and output arrays
    shr (TupRsingle tp) (TupRsingle tp)
    -- Operation we want to call
    NonFusibleR $ PTXForeign name True kernel
  where
    name = "fft_" ++ dimName ++ "_" ++ nameNum ++
      (if mode == Forward then "" else "_inverse")
    nameNum = case eR of
      NumericRfloat32 -> "float"
      NumericRfloat64 -> "double"

    tp :: ScalarType (Vec2 e)
    tp = VectorScalarType $ VectorType 2 $ case eR of
      NumericRfloat32 -> singleType
      NumericRfloat64 -> singleType

type Kernel sh e = ForeignAfun (SFunToEnv (FirstOrderSArgs (In sh (Vec2 e) -> Out sh (Vec2 e) -> ())))

execute :: NumericR e -> CUDA.Stream -> DevicePtr (Vec2 e) -> DevicePtr (Vec2 e) -> CSign -> CufftHandle -> IO ForeignCleanup
execute eR stream input output sign plan = do
  () <- case eR of
    NumericRfloat32 ->
      execFloat stream plan input output sign
    NumericRfloat64 ->
      execDouble stream plan input output sign
  -- TODO: Instead of destroying the plan, we could store the plan in a cache,
  -- and reuse it if we later need a plan of the same size.
  -- Reuse can directly happen on the same stream,
  -- or after the ForeignCleanup code runs on other streams.
  -- This way we could also use extensible plans, to repurpose an existing plan
  -- for a different size:
  -- https://docs.nvidia.com/cuda/cufft/index.html#cufft-extensible-plans
  return $ ForeignCleanup $ Just $ planDestroy plan

isDouble :: NumericR e -> Int8
isDouble NumericRfloat32 = 0
isDouble NumericRfloat64 = 1

-- Internals
-- ---------

type CufftHandle = CInt
type CSign = Int8

-- Plan creation
foreign import ccall unsafe "accelerate_ptx_fft_plan_many" planMany
  :: Int8 -> CSign -> Int64 -> Int64 -> IO CufftHandle
foreign import ccall unsafe "accelerate_ptx_fft_plan_dim2" planDim2
  :: Int8 -> CSign -> Int64 -> Int64 -> IO CufftHandle
foreign import ccall unsafe "accelerate_ptx_fft_plan_dim3" planDim3
  :: Int8 -> CSign -> Int64 -> Int64 -> Int64 -> IO CufftHandle

-- Plan execution
foreign import ccall unsafe "accelerate_ptx_fft_exec_float" execFloat
  :: CUDA.Stream -> CufftHandle -> DevicePtr (Vec2 Float) -> DevicePtr (Vec2 Float) -> CSign -> IO ()
foreign import ccall unsafe "accelerate_ptx_fft_exec_double" execDouble
  :: CUDA.Stream -> CufftHandle -> DevicePtr (Vec2 Double) -> DevicePtr (Vec2 Double) -> CSign -> IO ()

-- Other
foreign import ccall unsafe "accelerate_ptx_fft_plan_destroy" planDestroy
  :: CufftHandle -> IO ()
