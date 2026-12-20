library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

-- Shared helpers for the min-sum decoder
package bp_pkg is
  function clog2(n : positive) return natural;
  function acc_width(q : positive; dv_max : positive) return positive;
  function sat(x : signed; q : positive) return signed;
end package bp_pkg;

package body bp_pkg is

  -- ceil(log2(n)), the bits needed to count 0..n-1
  function clog2(n : positive) return natural is
    variable bits : natural := 0;
    variable span : natural := 1;
  begin
    while span < n loop
      span := span * 2;
      bits := bits + 1;
    end loop;
    return bits;
  end function;

  -- VN accumulator: prior + dv messages, each in [-M, M], can't overflow q + ceil(log2(dv+1)) bits
  function acc_width(q : positive; dv_max : positive) return positive is
  begin
    return q + clog2(dv_max + 1);
  end function;

  -- Keep to the symmetric range [-M, M], M = 2^(q-1) - 1 and never wrap
  function sat(x : signed; q : positive) return signed is
    constant M : integer := 2**(q-1) - 1;
  begin
    if x > M then
      return to_signed(M, q);
    elsif x < -M then
      return to_signed(-M, q);
    else
      return resize(x, q);
    end if;
  end function;

end package body bp_pkg;
