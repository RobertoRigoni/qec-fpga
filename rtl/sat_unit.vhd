library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.bp_pkg.all;

-- Saturates an IN_W-bit value to a Q-bit message in [-M, M]
entity sat_unit is
  generic (
    IN_W : positive := 6;
    Q    : positive := 4
  );
  port (
    x : in  signed(IN_W-1 downto 0);
    y : out signed(Q-1 downto 0)
  );
end entity sat_unit;

architecture rtl of sat_unit is
begin
  y <= sat(x, Q);
end architecture rtl;
