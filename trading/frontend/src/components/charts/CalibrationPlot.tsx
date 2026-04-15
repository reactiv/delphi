import { useEffect, useRef } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import type { CalibrationBin } from '../../types'

interface CalibrationPlotProps {
  bins: CalibrationBin[]
  title?: string
}

export function CalibrationPlot({ bins, title }: CalibrationPlotProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<uPlot | null>(null)

  useEffect(() => {
    if (!containerRef.current || bins.length === 0) return

    const predicted = bins.map((b) => b.predicted)
    const actual = bins.map((b) => b.actual)

    // Perfect calibration line
    const minP = Math.min(...predicted)
    const maxP = Math.max(...predicted)

    const opts: uPlot.Options = {
      width: containerRef.current.clientWidth,
      height: 250,
      title: title || 'Calibration',
      scales: {
        x: { min: minP - 0.02, max: maxP + 0.02 },
        y: { min: minP - 0.02, max: maxP + 0.02 },
      },
      axes: [
        { label: 'Predicted', stroke: '#8b8fa3', grid: { stroke: '#2a2d3a' } },
        { label: 'Actual', stroke: '#8b8fa3', grid: { stroke: '#2a2d3a' } },
      ],
      series: [
        {},
        {
          label: 'Perfect',
          stroke: '#4a4d5a',
          width: 1,
          dash: [4, 4],
          points: { show: false },
        },
        {
          label: 'Model',
          stroke: '#4a9eff',
          width: 2,
          points: { show: true, size: 6, fill: '#4a9eff' },
        },
      ],
    }

    const data: uPlot.AlignedData = [
      new Float64Array(predicted),
      new Float64Array(predicted),  // perfect line: y = x
      new Float64Array(actual),
    ]

    chartRef.current?.destroy()
    chartRef.current = new uPlot(opts, data, containerRef.current)

    return () => {
      chartRef.current?.destroy()
      chartRef.current = null
    }
  }, [bins, title])

  if (bins.length === 0) {
    return <div className="loading">Not enough data for calibration plot</div>
  }

  return <div ref={containerRef} />
}
